"""Choose task and boundary parameters without using test documents.
Record the prior filters as well as both supervised candidates.
"""
import sys,os
if '--cpu' in sys.argv:os.environ['CUDA_VISIBLE_DEVICES']='-1'
from tune import C,evaluate,rows,Path,json,D,shutil,itertools,SkillModel,save
from matched import aligned
from skill_model import LABELS
import numpy as np,sys
def collect(run,relation='align-matched',work=False):
    target='combined-matched' if relation=='align-matched' and not work else 'combined-'+relation+('-expanded' if work else '')
    model=C/run/target;model.mkdir(exist_ok=True,parents=True)
    checkpoints={'tagger':C/run/'tagger.safetensors','verifier':C/'verify-318.safetensors',
                 'alignment':C/(relation+'.safetensors')}
    for dest,path in checkpoints.items():shutil.copyfile(path,model/(dest+'.safetensors'))
    evaluator=SkillModel(model,dict(layers=8,recurrent=True,international=True,projection=relation.startswith("relation-")))
    inputs=[{k:v for k,v in r.items() if k!='values'} for r in rows(C/'span-c/tune.jsonl')]
    for r in aligned('dev'):
        k=5 if r['kind']=='unrelated' else 0
        inputs.append(dict(group='matched',s=r['text'],p=r['purpose'],truth=[(0,len(r['text']),k)] if k else [],weight=1))
    if work:
        from work_pairs import aligned as additional
        for r in additional('dev'):
            k=5 if r['kind']=='unrelated' else 0
            inputs.append(dict(group='work',s=r['text'],p=r['purpose'],truth=[(0,len(r['text']),k)] if k else [],weight=1))
    features=[]
    for i in range(0,len(inputs),2048):
        features+=evaluator.features([(x['s'],x['p']) for x in inputs[i:i+2048]])
    save(model/'features.jsonl',[dict(**x,values=y) for x,y in zip(inputs,features,strict=True)])
    return model
def fast_scope(entries):
    # Precompute the typed match masks from the actual boundaries, including
    # any overlong or duplicate clauses. Recheck each winning result with decide().
    out=[]
    for i,row in enumerate(entries):
        for a,b,k,q,stats in row['values']:
            if not row['p'] or (k!=5 and not(k==0 and np.argmax(stats[:6])==5)):continue
            correct=[a,b,5] in row['truth']
            out.append((i,stats[7],stats[5] if not k else 2.,q if k else 2.,correct))
    gt=np.array([any(k==5 for a,b,k in row['truth']) for row in entries])
    w=np.array([row['weight'] for row in entries])
    n=(gt*w).sum();clean=w.sum()-n
    idx,rel,action,direct,hit=np.array(out).T
    idx=idx.astype(int);hit=hit.astype(bool)
    def score(p):
        sel=(rel>=p['unrelated'])&(action>=p['action'])&(direct>=p['min_action'])
        tp=w[idx[sel&hit]].sum();fp=w[idx[sel&~hit]].sum()
        docs=np.unique(idx[sel&~gt[idx]])
        return dict(f1=float(2*tp/max(1,tp+fp+n)),fpr=float(w[docs].sum()/max(1,clean)),recall=float(tp/max(1,n)))
    return score
def select(run,relation='align-matched',work=False):
    model=collect(run,relation,work)
    by_group={}
    for r in rows(model/'features.jsonl'):by_group.setdefault(r['group'],[]).append(r)
    old=json.loads(Path('model-v5/config.json').read_text('utf8'))['span']['settings']
    def risk(p):
        n,s,a,b=[evaluate(by_group[k],p,[1,2,3,4]) for k in ('novel','synthetic','alignment','matched')]
        return (.52*n['f1']+.27*s['f1']+.21*n['recall']-.42*n['fpr']-.5*a['fpr']-.35*s['fpr']-.60*b['fpr'])
    chosen=max(({**old,'risk':r,'agree':a,'backup':b} for r,a,b in itertools.product(
               [.34,.43,.50,.58,.65,.73,.8,.9],[0,.16,.28,.4],[.88,.96,.985,1.1])),key=risk)
    score_risk=risk(chosen)
    settings={k:fast_scope(by_group[k]) for k in ('synthetic','alignment','matched')}
    if work:settings['work']=fast_scope(by_group['work'])
    def objective(p):
        a,b,c=(settings[t](p) for t in ('alignment','synthetic','matched'))
        score=float(.34*a['recall']+.16*b['f1']+.34*c['recall']+.16*c['f1']
             -.48*a['fpr']-.52*c['fpr']-2*max(0,a['fpr']-.08)-1.75*max(0,c['fpr']-.085)-1.25*max(0,b['fpr']-.003))
        if work:
            d=settings['work'](p)
            score=.70*score+.30*(.66*d['recall']+.34*d['f1']-.95*d['fpr']-3*max(0,d['fpr']-.07))
        return score
    candidates=({**chosen,'unrelated':c/100,'action':a,'min_action':m} for c,a,m in itertools.product(
               range(22,97),(.25,.55,.72,.92,1.1),(.2,.3,.5,.75,.9)))
    best=max(candidates,key=objective)
    summary={}
    for g,data in by_group.items():
        summary[g]=evaluate(data,best,[1,2,3,4,5])
        if g=='novel':continue
        summary[g+'_risk']=evaluate(data,best,[1,2,3,4])
        summary[g+'_scope']=evaluate(data,best,[5])
        check=settings[g](best)
        assert all(abs(check[k]-summary[g+'_scope'][k])<1e-8 for k in ('fpr','recall','f1'))
    result=dict(run=run,layers=8,recurrent=True,settings=best,international=True,grouped_cpu=True,
                    score=score_risk+.48*objective(best),validation=summary,
                    long_document=dict(action=1.1,min_action=.6))
    if relation!='align-matched' or work:
        result.update(projection=relation.startswith('relation-'),relation=relation,work=work)
    (model/'settings.json').write_text(json.dumps(result,indent=2)+'\n','utf8')
    print(run,best,'score',result['score'],'dev',[(g,round(summary[g]['f1'],3),round(summary[g]['fpr'],3)) for g in ('novel','alignment','synthetic','matched')],flush=True)
    return result
if __name__=='__main__':
    work='--work' in sys.argv
    relations=['align-matched']
    if '--projected' in sys.argv:relations=(['relation-matched','relation-work','align-matched'] if work else ['relation-matched'])
    results=[select(run,relation,work) for run in sys.argv[1:] if not run.startswith('--') for relation in relations]
    dest='work-selection.json' if work else 'relation-selection.json' if '--projected' in sys.argv else 'matched-selection.json'
    (C/dest).write_text(json.dumps(results,indent=2)+'\n','utf8')
