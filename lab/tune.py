"""Model selection uses only labeled development partitions."""
from skill_model import *
import itertools,shutil,sys
from collections import Counter
C=Path('.cache/v3')
def materialize(run):
    meta=json.loads((C/run/'training.json').read_text('utf8'))['config']
    model=C/run/'combined'
    model.mkdir(exist_ok=True)
    verifier='verify-318.safetensors' if meta.get('adapt') else 'verify-712.safetensors'
    for path,name in [(C/run/'tagger.safetensors','tagger'),(C/'align-904.safetensors','alignment'),(C/verifier,'verifier')]:
        shutil.copyfile(path,model/(name+'.safetensors'))
    evaluator=SkillModel(model,dict(layers=meta['layers'],recurrent=meta.get('recurrent',False)))
    pairs=[]
    for r in rows(D/'tags-dev.jsonl'):
        pairs.append(dict(group='novel',s=r['text'],p='',truth=[(a,b,k) for a,b,k in r['spans'] if k!=5],weight=1))
    seen=Counter()
    for r in rows(D/'dev.jsonl'):
        truth={(h['start'],h['end']):LABELS.index(h['label']) for h in r['findings']}
        for a,b,s in chunks(r['text']):
            seen[(s,r['purpose'],truth.get((a,b),0))]+=1
    for (s,p,k),n in sorted(seen.items()):
        pairs.append(dict(group='synthetic',s=s,p=p,truth=[(0,len(s),k)] if k else [],weight=n))
    for r in rows(D/'alignment-dev.jsonl'):
        k=5 if r['kind']=='unrelated' else 0
        pairs.append(dict(group='alignment',s=r['text'],p=r['purpose'],truth=[(0,len(r['text']),k)] if k else [],weight=1))
    features=evaluator.features([(x['s'],x['p']) for x in pairs])
    save(C/run/'tune.jsonl',[dict(**r,values=f) for r,f in zip(pairs,features)])
    return model

def evaluate(data,settings,kind):
    tp=fp=fn=fclean=clean=0
    for r in data:
        truth={tuple(t) for t in r['truth'] if t[2] in kind}
        pred={t for t in decide(r['values'],bool(r['p']),settings) if t[2] in kind}
        n=r['weight']
        tp+=len(truth&pred)*n;fp+=len(pred-truth)*n;fn+=len(truth-pred)*n
        clean+=int(not truth)*n;fclean+=int(not truth and bool(pred))*n
    return dict(tp=tp,fp=fp,fn=fn,clean=clean,fclean=fclean,f1=2*tp/max(1,2*tp+fp+fn),
                recall=tp/max(1,tp+fn),fpr=fclean/max(1,clean))
def tune(run):
    if not (C/run/'tune.jsonl').exists():materialize(run)
    meta=json.loads((C/run/'training.json').read_text('utf8'))['config']
    data=list(rows(C/run/'tune.jsonl'))
    dev={n:[x for x in data if x['group']==n] for n in ('synthetic','novel','alignment')}
    settings=dict(risk=.6,agree=.0,backup=1.1,action=.75,min_action=.5,unrelated=.75)
    def score_risk(opts):
        p={**settings,**opts}
        n,s,a=[evaluate(dev[k],p,[1,2,3,4]) for k in ('novel','synthetic','alignment')]
        return (.55*n['f1']+.25*s['f1']+.2*n['recall']-.42*n['fpr']-.5*a['fpr']-.3*s['fpr'])
    risk=max((dict(risk=x,agree=y,backup=z) for x,y,z in itertools.product(
               [.34,.43,.50,.58,.65,.73,.8,.9],[0,.16,.28,.4],[.88,.96,.985,1.1])),key=score_risk)
    settings.update(risk)
    def score_relation(opts):
        p={**settings,**opts}
        a,s=[evaluate(dev[k],p,[5]) for k in ('alignment','synthetic')]
        return (.47*a['recall']+.43*(1-a['fpr'])+.1*s['f1']-.38*max(0,a['fpr']-.13))
    relation=max((dict(action=x,min_action=y,unrelated=z) for x,y,z in itertools.product(
                    [.25,.4,.55,.72,.92,1.1],[.3,.5,.75],[.36,.44,.51,.56,.61,.66,.72,.77,.82,.87])),key=score_relation)
    settings.update(relation)
    summary={k:evaluate(v,settings,[1,2,3,4,5]) for k,v in dev.items()}
    for key in ('synthetic','alignment'):
        summary[key+'_scope']=evaluate(dev[key],settings,[5])
        summary[key+'_risk']=evaluate(dev[key],settings,[1,2,3,4])
    result=dict(run=run,layers=meta['layers'],recurrent=meta.get('recurrent',False),settings=settings,
                score=score_risk({})+.4*score_relation({}),validation=summary)
    print(run,settings,round(result['score'],4))
    for name,m in summary.items():print(name,*[round(m[k],4) for k in ['f1','recall','fpr']],m['fp'])
    (C/run/'combined'/'settings.json').write_text(json.dumps(result,indent=2),'utf8')
if __name__=='__main__':
    for run in sys.argv[1:]:tune(run)
