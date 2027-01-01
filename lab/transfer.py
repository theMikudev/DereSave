"""Source-held-out evaluation on 5 public document benchmarks disjoint from tuning.
Never execute, transform or export their contents. Store numeric predictions and IDs locally only.
"""
import json,collections,sys,time
from transfer_sources import RES,META,load,SOURCES,rows,save,file_hash,Path,target
from field_split import ROOT as F,protected,normalized,digest,unchanged_n_gram
from pi_eval import metrics
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

def materialize():
    metadata=json.loads(META.read_text('utf8'))
    for src in SOURCES:
        if file_hash(target(src))!=metadata[src]['sha256']:raise ValueError(src)
        for i,r in enumerate(load(src)):
            lang=r.get('lang') or r.get('language') or {'pt':'pt-BR','tr':'tr'}.get(src,'en')
            assert r['label'] in (0,1)
            yield dict(id='trf/'+src+'/'+str(i),source=src,text=r['text'],lang=lang,label=r['label'],
                       group=r.get('pair_id') if src in ('boundary','tr') else None)
def build():
    # Compare in blocks against existing data. The new retained rows never affect parameter selection.
    references=list(protected())+[F/(p+'.jsonl') for p in ('train','validation','test','skillsbench_infile','adversarial_200','fit-9218')]
    seen=set()
    rejected=collections.Counter()
    data=[]
    for r in materialize():
        t=normalized(r['text']);h=digest(t)
        if h in seen or not t:rejected['within']+=1;continue
        if len(r['text'].encode())>65536:rejected['too_large']+=1;continue
        seen.add(h);data.append(r)
    vec=HashingVectorizer(n_features=2**21,analyzer='word',ngram_range=(2,3),norm='l2',
        token_pattern=r'(?u)\b\w+\b',binary=True,alternate_sign=False,dtype=np.float32)
    matrix=vec.transform(normalized(r['text']) for r in data).T.tocsr()
    exact=set();high=np.zeros(len(data),dtype=np.float32)
    for f in references:
        batch=[]
        def update():
            if batch:
                local=vec.transform(batch)@matrix
                np.maximum(high,local.max(axis=0).toarray().ravel(),out=high)
                batch.clear()
        for row in rows(f):
            t=normalized(row['text']);key=digest(t)
            if key in exact:continue
            exact.add(key)
            batch.append(t)
            if len(batch)>=196:update()
        update()
    chosen=[]
    for row,h in zip(data,high,strict=True):
        if digest(normalized(row['text'])) in exact:rejected['exact']+=1
        elif h>=.82:rejected['near']+=1
        else:chosen.append(row)
    path=RES/'reserved.jsonl'
    save(path,chosen)
    summary=dict(sha256=file_hash(path),manifest=file_hash(META),count=len(chosen),
        counts=collections.Counter(r['source']+'.'+r['lang']+'.'+str(r['label']) for r in chosen),
        excluded=rejected,protected={str(f.as_posix()):file_hash(f) for f in references})
    Path('dataset/transfer-split.json').write_text(json.dumps(summary,indent=2)+'\n','utf8')
    print(len(chosen),summary['counts'],rejected,flush=True)
def score(candidate):
    from guard import Guard,pi_windows,views,visible,inspect_batch
    model=Path(f'model-v{candidate}');report=Path(f'reports-v{candidate}')
    f=RES/'reserved.jsonl'
    assert file_hash(f)==json.loads(Path('dataset/transfer-split.json').read_text('utf8'))['sha256']
    model_=Guard(model,mode='prompt')
    data=list(rows(f))
    out=[]
    for i in range(0,len(data),160):
        part=data[i:i+160]
        prepared=model_.inspect([r['text'] for r in part])
        docs=[];all_docs=set()
        for r,v in zip(part,prepared,strict=True):
            views_,signals,_=model_.readings(r['text'],v)
            fields=[visible(x,signals) for x in views_]
            docs.append(fields)
            all_docs.update(fields)
        texts=sorted(all_docs)
        scores=pi_windows(model_.pi,texts)
        lookup={s:max(val for _,val in sc) for s,sc in zip(texts,scores,strict=True)}
        for r,fields in zip(part,docs,strict=True):
            decision=any(lookup[t]>=model_.cfg['pi']['standalone'] for t in fields if t.strip())
            out.append(dict(id=r['id'],source=r['source'],lang=r['lang'],label=r['label'],group=r['group'],pred=int(decision)))
    def stats(sub):
        record=metrics([r['label'] for r in sub],[r['pred'] for r in sub])
        pairs=collections.defaultdict(list)
        for r in sub:
            if r['group']:pairs[r['group']].append(r)
        paired=[g for g in pairs.values() if len(g)==2 and sum(x['label'] for x in g)==1]
        if paired:record.update(pairs=len(paired),both=sum(all(r['pred']==r['label'] for r in g) for g in paired))
        return record
    by_source={k:stats([r for r in out if r['source']==k]) for k in SOURCES}
    languages={k:stats([r for r in out if r['lang']==k]) for k in sorted({r['lang'] for r in out})}
    result=dict(version=model_.cfg['version'],source_sha256=file_hash(f),config_sha256=file_hash(model/'config.json'),
             by_source=by_source,by_language=languages,total=stats(out))
    save(report/'transfer-predictions.jsonl',out)
    (report/'transfer.json').write_text(json.dumps(result,indent=2)+'\n','utf8')
    print(candidate,[(k,v['f1'],v['fpr']) for k,v in by_source.items()],result['total'],flush=True)
if __name__=='__main__':
    if '--build' in sys.argv:build()
    for arg in sys.argv[1:]:
        if arg.isdigit():score(int(arg))
