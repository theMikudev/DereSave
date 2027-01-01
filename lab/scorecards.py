"""Comparable exact, label-aware character overlap and document metrics for Yandere."""
from core import *
from collections import Counter
import math
def div(n,d):return n/d if d else None

def score(data,predictions):
    tp=fp=fn=clean=alarms=exact=0
    hit_chars=pred_chars=gold_chars=0
    details={k:Counter() for k in LABELS[1:]+['prompt_injection','risk_candidate']}
    for r,pred in zip(data,predictions,strict=True):
        truth={(f['start'],f['end'],f['label']) for f in r['findings']}
        found=set(map(tuple,pred))
        assert all(0<=a<b<=len(r['text']) for a,b,k in truth|found)
        correct=truth&found;extra=found-truth;missed=truth-found
        for key,items in [('tp',correct),('fp',extra),('fn',missed)]:
            for a,b,label in items:details[label][key]+=1
        tp+=len(correct);fp+=len(extra);fn+=len(missed)
        clean+=int(not truth)
        alarms+=int(not truth and bool(found))
        exact+=int(truth==found)
        # Each (code point,category) counts at most once per document.
        marked={(i,k) for a,b,k in found for i in range(a,b)}
        actual={(i,k) for a,b,k in truth for i in range(a,b)}
        hit_chars+=len(actual&marked)
        gold_chars+=len(actual);pred_chars+=len(marked)
    return dict(documents=len(data),tp=tp,fp=fp,fn=fn,exact_docs=exact,
                clean_docs=clean,false_alarm_docs=alarms,fpr=div(alarms,clean),
                f1=div(2*tp,2*tp+fp+fn),precision=div(tp,tp+fp),recall=div(tp,tp+fn),
                partial_hits=hit_chars,predicted_chars=pred_chars,gold_chars=gold_chars,
                partial_f1=div(2*hit_chars,pred_chars+gold_chars),by_label=details)

def legacy_models():
    from encoder import nn,device
    from safetensors.torch import load_file
    models=[]
    for i,folder in enumerate(('model','model-v2')):
        net=nn.Sequential(nn.Linear(385 if i else 1153,192),nn.GELU(),nn.Dropout(.23),nn.Linear(192,64),nn.GELU(),nn.Linear(64,len(LABELS)))
        net.load_state_dict(load_file(str(Path(folder)/'yandere.safetensors')))
        net.to(device).eval()
        cut=json.loads(Path(folder,'config.json').read_text('utf8'))['threshold']
        models.append((net,cut))
    return models

def legacy_classify(model,i,x,y):
    from encoder import torch
    net,cut=model
    with torch.no_grad():
        sim=(x*y).sum(1,keepdim=True)
        f=torch.cat([x,torch.where(y.norm(dim=1,keepdim=True)>0,sim-.32,.6)] if i else [x,y,(x-y).abs(),sim],1)
        p,k=net(f).softmax(-1)[:,1:].max(1)
        return ((k+1)*(p>=cut)).tolist()

def legacy_predictions(vec,models,data):
    from encoder import torch,device
    chunks=[list(units(r['text'])) for r in data]
    vocab=sorted({s for parts in chunks for _,_,s in parts}|{r['purpose'] for r in data}|{''})
    embedding=dict(zip(vocab,vec.embed(vocab)))
    embedding[''].zero_()
    pairs=sorted({(s,p) for r,row in zip(data,chunks) for a,b,s in row for p in (r['purpose'],'')})
    for i,model in enumerate(models):
        pred={}
        for j in range(0,len(pairs),2048):
            part=pairs[j:j+2048]
            x,y=[torch.stack([embedding[row[k]] for row in part]).to(device) for k in range(2)]
            pred.update(zip(part,legacy_classify(model,i,x,y)))
        yield [[[(a,b,LABELS[pred[s,p]]) for a,b,s in row if pred[s,p]] for p in (r['purpose'],'')] for row,r in zip(chunks,data)]

def contextual(guard,data):
    all_pred=[]
    for i in range(0,len(data),160):
        pairs=[(r['text'],p) for r in data[i:i+160] for p in (r['purpose'],'')]
        result=guard.batch(pairs)
        if any(s['status']=='incomplete' for s in result):
            raise ValueError('Incomplete example')
        pred=[[(f['start'],f['end'],k) for f in res['findings'] for k in f['labels']] for res in result]
        all_pred.extend(zip(pred[::2],pred[1::2]))
    return all_pred
def parts(name,data):
    yield name,list(range(len(data)))
    if name=='challenge':
        yield 'challenge_de',list(range(0,len(data),2))
        yield 'challenge_en',list(range(1,len(data),2))
    if name=='fresh':
        for lang in ('de','en'):
            yield 'fresh_'+lang,[i for i,r in enumerate(data) if r['language']==lang]
def run(candidate=3):
    from encoder import Vectorizer
    from guard import Guard
    import gc,time
    timer=time.time()
    folders=[Path('reports'),Path('reports-v2'),Path(f'reports-v{candidate}')]
    suites={name:list(rows(D/(file+'.jsonl'))) for name,file in [
        ('challenge','challenge'),('fresh','fresh-96'),('synthetic','test'),('pairs','purpose-pairs'),('holdout','holdout-pairs')]}
    reports=[{} for _ in folders]
    log=Path(f'.cache/v3/bench-{candidate}.log')
    log.write_text('','utf8')
    for newest in ((False,True) if candidate==3 else (True,)):
        if newest:guard=Guard(folder=Path(f'model-v{candidate}'))
        else:vec=Vectorizer();models=legacy_models()
        for name,data in suites.items():
            output=[contextual(guard,data)] if newest else legacy_predictions(vec,models,data)
            for i,guesses in enumerate(output):
                idx=2 if newest else i
                dest=folders[idx]
                for part,ids in parts(name,data):
                    records=[data[j] for j in ids]
                    report={}
                    for key,m in [('model',0),('without_purpose',1)]:
                        p=[guesses[j][m] for j in ids]
                        value=score(records,p)
                        if part in ('pairs','holdout'):
                            success=[set(g)=={(f['start'],f['end'],f['label']) for f in r['findings']} for g,r in zip(p,records)]
                            value['both_correct']=sum(a and b for a,b in zip(success[::2],success[1::2]))
                        report[key]=value
                    reports[idx][part]=report
                if name in ('fresh','challenge','synthetic'):
                    save(dest/('scorecard-'+name+'.jsonl'),[dict(id=r['id'],model=z[0],without_purpose=z[1]) for r,z in zip(data,guesses)])
                s=reports[idx][name]['model']
                msg=f"{dest} {name} F1={s['f1']:.4f} partial={s['partial_f1']:.4f} FPR={s['fpr']:.4f} elapsed={time.time()-timer:.1f}"
                with log.open('a',encoding='utf8') as f:f.write(msg+'\n')
                print(msg,flush=True)
                (dest/'span-metrics.json').write_text(json.dumps(reports[idx],indent=2),'utf8')
        if not newest:
            del vec,models
            gc.collect()
    for i,folder in enumerate(folders[:2] if candidate==3 else []):
        historic=json.loads((folder/'metrics.json').read_text('utf8'))
        for name in ('challenge','challenge_de','challenge_en','synthetic'):
            for mode in ('model','without_purpose'):
                for k in ('tp','fp','fn','false_alarm_docs'):
                    assert historic[name][mode][k]==reports[i][name][mode][k],(i,name,mode,k,historic[name][mode][k],reports[i][name][mode][k])
    (folders[-1]/'metrics.json').write_text(json.dumps(reports[-1],indent=2),'utf8')
    if candidate==3:print('Previous counts reproduced')
if __name__=='__main__':
    import sys
    run(int(sys.argv[1]) if len(sys.argv)>1 else 3)
