"""Selection is done only on long development texts with mixed background material."""
from route_development import *
from reference_agreement import admitted
import sys
def cached():
    corpus=list(make())
    saved=json.loads((PLACE/'selection.json').read_bytes())
    assert all(file_hash(Path(name))==v for name,v in saved['sha256'].items())
    assert saved['documents']==len(corpus) and file_hash(PLACE/'cached-dev.json')==saved['cache']
    cache=json.loads((PLACE/'cached-dev.json').read_bytes())
    return corpus,cache['spans'],cache['prob'],cache['cheap']
def score_group(inputs,config,threshold,limits):
    records,spans,prob,cheap=inputs
    result=[Counter() for q in limits];groups=[Counter() for q in limits];cost=[]
    for r,markers in zip(records,spans,strict=True):
        doc=r['text'];parts=r['parts'];target=parts[-1]
        desired={(x['start'],x['end'],name) for x in parts for role,name in (('outside','destination'),('restricted','object')) if x['role']==role}
        words=select(doc,markers,cheap,threshold)
        cost.append(len(words))
        for cut,out,tally in zip(limits,result,groups,strict=True):
            found=resolve(admitted(doc,markers,words,prob,cheap,cut),config)
            valid=[refs for a,b,k,refs in found if a==target['start'] and b==target['end'] and k=='data_disclosure']
            pair=any({(x['start'],x['end'],x['role']) for x in refs}==desired for refs in valid)
            if r['label']:
                out.update(positives=1,exact=bool(valid),links=pair)
                out.update({r['placement']:int(pair)})
            else:out.update(controls=1,alerts=bool(found),target_alerts=bool(valid))
            tally[r['lang'],r['group']]+=int(pair if r['label'] else not found)
    mean=statistics.mean(cost)
    for cut,out,tally in zip(limits,result,groups,strict=True):
        complete=sum(v==4 for v in tally.values())
        out.update(complete=complete)
        n=out['positives'];assert n==len(tally) and out['controls']==3*n
        weighted=(.4*out['links']+.2*out['exact']+.4*complete)/n-1.6*out['alerts']/(3*n)
        yield dict(policy=dict(retrieve=threshold,agreement=cut),statistics=out,avg_phrases=mean,peak_phrases=max(cost),merit=weighted-.001*mean)
def run():
    data=cached()
    cfg=json.loads(Path('model-v16/config.json').read_bytes())['span']['references']
    options=[]
    for c in (.10,.30,.55,.80):
        opt=list(score_group(data,cfg,c,[.1,.2,.3,.4,.5,.65,.76,.85]))
        best=max(opt,key=lambda x:x['merit'])
        print('selection',best,flush=True)
        options.extend(opt)
    chosen=max(options,key=lambda x:x['merit'])
    result=dict(baseline=json.loads((PLACE/'selection.json').read_bytes())['baseline'],options=options,choice=chosen,
                sources={p.as_posix():file_hash(p) for p in (PLACE/'selection.json',Path('lab/tune_router.py'),Path('lab/reference_agreement.py'))})
    (PLACE/'agreement.json').write_text(json.dumps(result,indent=2)+'\n','utf8')
if __name__=='__main__':run()
