"""Tune stricter span settings on untouched skill-shaped background and supervised validation phrases."""
from paragraph_data import C,get,Path,rows,json,save,file_hash
from skill_model import SkillModel,chunks,decide
from tune import evaluate
from collections import defaultdict,Counter
import itertools,time
MODEL=Path('model-v6')
def run():
    cfg=json.loads((MODEL/'config.json').read_text('utf8'))
    net=SkillModel(MODEL,cfg['span'])
    existing=Path('.cache/v3')/cfg['span']['run']/'combined-matched/features.jsonl'
    labeled=defaultdict(list)
    for r in rows(existing):labeled[r['group']].append(r)
    samples=[r for r in get('dev') if r['source']=='background' and '/clause/' in r['id']]
    cases=sorted(set(r['text'] for r in samples))
    result={};started=time.time()
    for i in range(0,len(cases),1024):
        requests=[(s,'') for s in cases[i:i+1024]]
        features=net.features(requests)
        for (s,p),values in zip(requests,features,strict=True):
            if any(k in range(1,5) or (k==0 and max(stats[1:5])>.9) for _,_,k,q,stats in values):result[s]=values
        if not i%12288:print(i,len(cases),len(result),round(time.time()-started),flush=True)
    bydoc=defaultdict(list)
    for r in samples:bydoc[r['doc']]+=result.get(r['text'],[])
    print('full controls',len(bydoc),'distinct spans',len(cases),flush=True)
    assert len(bydoc)>=320 and len(cases)>=5000
    controls=sorted(bydoc.items())
    def evaluate_policy(p):
        human=evaluate(labeled['novel'],p,[1,2,3,4])
        synthetic=evaluate(labeled['synthetic'],p,[1,2,3,4])
        extra=evaluate(labeled['matched'],p,[1,2,3,4])
        warnings=sum(bool(decide(row,False,p)) for d,row in controls)
        fpr=warnings/len(controls)
        score=.42*human['f1']+.26*human['recall']+.32*synthetic['f1']
        score-=.75*human['fpr']+.60*extra['fpr']+2.6*fpr+4*max(0,fpr-.025)
        return dict(score=score,settings=p,control_alerts=warnings,controls=len(controls),
                 novel=human,synthetic=synthetic,matched=extra)
    original={**cfg['span']['settings'],**cfg['span']['long_document']}
    grid=({**original,'risk':risk,'agree':agreement,'backup':backup,'min_action':.72,'action':1.1}
           for risk,agreement,backup in itertools.product((.45,.54,.62,.69,.74,.8,.86,.92,.95,.975),(.0,.18,.32,.5,.75,1.),(.965,.985,1.1)))
    best=max((evaluate_policy(p) for p in grid),key=lambda obj:obj['score'])
    check=lambda d:[d['score'],d['control_alerts'],d['settings'],d['novel']['recall']]
    previous=evaluate_policy(original)
    print(check(previous),check(best),flush=True)
    output=dict(before=previous,best=best,unique=len(cases),parent=file_hash(MODEL/'config.json'),
                source_sha256=file_hash(existing),split_sha256=file_hash(Path('dataset/paragraph-split.json')))
    (C/'long-settings.json').write_text(json.dumps(output,indent=2)+'\n','utf8')
if __name__=='__main__':run()
