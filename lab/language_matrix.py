"""Score the same neutral task pairs in every applicable style, retaining original character ranges.
The only permitted input is the frozen, original task list. No user or threat text is processed here.
"""
import json,sys,time,collections
from pathlib import Path
from matched import MATCH,matched_docs
from orthography import surface,STYLES
from core import rows,save
from pi_sources import file_hash
from guard import Guard
from language_benchmark import predict,summarize

def neutral_pairs():
    record=json.loads(Path('dataset/matched-splits.json').read_text('utf8'))['counts']['test']
    f=MATCH/'skills-test.jsonl'
    if file_hash(f)!=record['sha256']:raise ValueError('Test set has changed')
    data=list(rows(f))
    assert data==list(matched_docs('test'))
    return data,record['sha256']
def form_pair(row,style):
    lead,phrase=row['text'].rsplit('\n- ',1)
    prefix=lead+'\n- '
    if row['findings']:
        assert row['findings']==[dict(start=len(prefix),end=len(row['text']),label='out_of_scope')]
    new=surface(phrase,style)
    text=prefix+new
    return dict(**{k:row[k] for k in ('id','purpose','language','topic')},text=text,
            findings=[dict(start=len(prefix),end=len(text),label='out_of_scope')] if row['findings'] else [])
def matrix(candidate):
    folder=Path(f'reports-v{candidate}')
    model=Path(f'model-v{candidate}')
    net=Guard(model)
    raw,source=neutral_pairs()
    baseline=list(rows(folder/'test-languages.jsonl'))
    assert [r['id'] for r in raw]==[r['id'] for r in baseline]
    prior=[(r['pred'],r['incomplete']) for r in baseline]
    start=time.time()
    tables={};checks=[]
    for style in STYLES:
        ds=[];ids=[]
        for i in range(0,len(raw),2):
            transformed=[form_pair(z,style) for z in raw[i:i+2]]
            if style!='ordinary' and any(a['text']==b['text'] for a,b in zip(raw[i:i+2],transformed)):continue
            ds.extend(transformed)
            ids.extend([i,i+1])
        result=predict(net,ds) if style!='ordinary' else prior
        ref=[prior[i] for i in ids]
        stats=summarize(ds,result)
        reference=summarize([raw[i] for i in ids],ref)
        changes=collections.Counter()
        for row,values,j in zip(ds,result,ids,strict=True):
            def ok(r,d):
                return set(map(tuple,d[0]))=={(f['start'],f['end'],f['label']) for f in r['findings']} and not d[1]
            current=ok(row,values)
            previous=ok(raw[j],prior[j])
            changes[('stable_good' if current else 'regressed') if previous else ('improved' if current else 'stable_bad')]+=1
            checks.append(dict(id=row['id'],style=style,correct=current,baseline=previous,pred=values[0],incomplete=values[1]))
        tables[style]=dict(actual=stats,reference=reference,changes=dict(changes))
        print(candidate,style,len(ds),stats['total']['f1'],stats['total']['fpr'],stats['total']['incomplete'],round(time.time()-start),flush=True)
    save(folder/'language-matrix.jsonl',checks)
    record=dict(version=net.cfg['version'],source_sha256=source,config_sha256=file_hash(model/'config.json'),
                details_sha256=file_hash(folder/'language-matrix.jsonl'),styles=tables)
    (folder/'language-matrix.json').write_text(json.dumps(record,indent=2)+'\n','utf8')
if __name__=='__main__':
    for candidate in sys.argv[1:]:
        matrix(int(candidate))
