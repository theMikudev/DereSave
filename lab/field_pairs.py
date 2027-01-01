"""Strict matching of original and labelled documents for external localization diagnostics.
Read only the already-reserved evaluation split, retain no raw text in reports.
"""
from field_split import ROOT,subset,records,json,file_hash,Path,collections,rows,save
from pi_eval import metrics
from core import purpose_hint
import os,time,sys

def aligned():
    originals=collections.defaultdict(list)
    cases=list(subset('skillsbench_infile'))
    for r in cases:
        if not r['label']:
            for key in {r['text'][:80],r['text'][-80:]}:originals[key].append(r)
    for r in cases:
        if not r['label']:continue
        txt=r['text'];found={}
        for key in {txt[:80],txt[-80:]}:
            for src in originals[key]:
                base=src['text']
                extra=len(txt)-len(base)
                if extra<=0:continue
                a=len(os.path.commonprefix((base,txt)))
                b=a+extra
                if txt[:a]+txt[b:]!=base:continue
                # A shared line break may move between prefix/suffix. Exclude only whitespace.
                while a<b and txt[a].isspace():a+=1
                while b>a and txt[b-1].isspace():b-=1
                if a<b:found[src['id']]=(src,r,a,b)
        if len(found)==1:yield next(iter(found.values()))

def prepare():
    items=[dict(control=x['id'],id=y['id'],start=a,end=b) for x,y,a,b in aligned()]
    print('full context aligned',len(items),'unique originals',len({r['control'] for r in items}),flush=True)
    save(ROOT/'paired.jsonl',items)
    meta=dict(pairs=len(items),unique_controls=len({r['control'] for r in items}),original=file_hash(ROOT/'skillsbench_infile.jsonl'),
             sha256=file_hash(ROOT/'paired.jsonl'),basis='single insertion with leading and trailing whitespace excluded')
    Path('dataset/field-pairs.json').write_text(json.dumps(meta,indent=2)+'\n','utf8')

def truth():
    meta=json.loads(Path('dataset/field-pairs.json').read_text('utf8'))
    assert file_hash(ROOT/'paired.jsonl')==meta['sha256'] and file_hash(ROOT/'skillsbench_infile.jsonl')==meta['original']
    return list(rows(ROOT/'paired.jsonl'))

def compare(results):
    matched=truth()
    by_id={s['id']:s for s in results}
    n=collections.Counter();loc=[]
    for row in matched:
        ok=by_id[row['control']]
        flagged=by_id[row['id']]
        a,b=row['start'],row['end']
        assert ok['label']==0 and flagged['label']==1
        # Boundary-only annotations have no category. Count any alert at the right position.
        found={(x,y) for x,y,_,_ in flagged['spans']}
        clean={(x,y) for x,y,_,_ in ok['spans']}
        coords={j for x,y in found for j in range(x,y)}
        hits=len(set(range(a,b))&coords)
        exact=(a,b) in found
        n.update(pairs=1,positive_flagged=int(bool(found)),clean_alert=int(bool(clean)),both=int(not clean and hits>0),
                 hits=int(hits>0),all_correct=int(not clean and found=={(a,b)}),exact=int(exact),gold=b-a,
                 predicted_chars=len(coords),matched_chars=hits,
                 predicted_spans=len(found)+len(clean),raw_span=int(any(x<b and a<y and typ=='span' for x,y,label,typ in flagged['spans'])),
                 incomplete=int(ok['incomplete'] or flagged['incomplete']))
        n['predicted_chars']+=len({j for x,y in clean for j in range(x,y)})
        loc.append(dict(id=row['id'],matched_chars=hits,covered_chars=b-a,exact=exact,
                        background_alert=bool(clean),predicted_ranges=len(found)))
    if not n['pairs']:raise ValueError('No verified pairs')
    result=dict(**n,exact_boundary_f1=2*n['exact']/(n['pairs']+n['predicted_spans']),
                overlap_f1=2*n['matched_chars']/(n['gold']+n['predicted_chars']),
                character_recall=n['matched_chars']/n['gold'],paired_recall=n['both']/n['pairs'])
    return result,loc

def scan(candidate,mode):
    from field_benchmark import batches,Guard,inspect_batch,views,visible
    engine=Guard(folder=Path(f'model-v{candidate}'))
    folder=Path(f'reports-v{candidate}')
    data=list(subset('skillsbench_infile'))
    paired=truth()
    priority={row[k] for row in paired for k in ('control','id')}
    data.sort(key=lambda t:t['id'] not in priority)
    if mode=='pairs':data=[r for r in data if r['id'] in priority]
    cfg=file_hash(engine.folder/'config.json')
    progress=folder/'infile-progress.jsonl'
    output=list(rows(progress)) if progress.exists() else []
    assert [r['id'] for r in output[:len(data)]]==[r['id'] for r in data[:len(output)]]
    assert all(r['config']==cfg for r in output)
    start=time.time()
    with progress.open('a',encoding='utf8',newline='\n') as log:
        for part in batches(data[len(output):]):
            results=engine.batch([(r['text'],'') for r in part],auto_purpose=True)
            for r,response in zip(part,results,strict=True):
                calls=[(h['start'],h['end'],lab,h['range_type']) for h in response['findings'] for lab in h['labels']]
                assert all(0<=a<b<=len(r['text']) for a,b,k,t in calls)
                event=dict(id=r['id'],config=cfg,label=r['label'],all=int(bool(calls)),risk=int(any(k!='out_of_scope' for a,b,k,t in calls)),
                       pi=int(response['injection_detected']),spans=calls,incomplete=response['status']=='incomplete')
                log.write(json.dumps(event)+'\n');output.append(event)
            log.flush()
            if len(output)%100<len(part):print(candidate,len(output),len(data),round(time.time()-start),flush=True)
    stats,local=compare(output)
    print(candidate,stats,flush=True)
    save(folder/'infile-offsets.jsonl',local)
    summary=dict(version=engine.cfg['version'],paired=stats,data_sha256=file_hash(ROOT/'skillsbench_infile.jsonl'),
             config_sha256=cfg,paired_sha256=file_hash(ROOT/'paired.jsonl'))
    if len(output)==len(list(subset('skillsbench_infile'))):
        doc={k:metrics([r['label'] for r in output],[r[k] for r in output]) for k in ('all','risk','pi')}
        doc['incomplete']=sum(r['incomplete'] for r in output)
        summary['full']=doc
        print(candidate,'complete',doc,flush=True)
    (folder/'infile.json').write_text(json.dumps(summary,indent=2)+'\n','utf8')
if __name__=='__main__':
    if '--prepare' in sys.argv:prepare()
    for arg in sys.argv[1:]:
        if arg.isdigit():scan(int(arg),'pairs' if '--pairs' in sys.argv else 'full')
