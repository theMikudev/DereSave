from infer import *
import subprocess,collections
output=Path('reports-v2' if V2 else 'reports')
output.mkdir(exist_ok=True)
model,cut=load()
tests=list(rows(D/'test.jsonl'))
challenge=list(rows(D/'challenge.jsonl'))
field=list(rows('.cache/field.jsonl'))
for r in field:r.update(purpose='',findings=[])
known=tests+challenge
def vocab(items):return sorted({v for r in items for _,_,v in units(r['text'])})
fieldwords=vocab(field)
words=sorted(set(vocab(known)+[r['purpose'] for r in known]+['']))
lookup={s:i for i,s in enumerate(words+fieldwords)}
x=torch.cat([vectors(words,'bench'),vectors(fieldwords,'field')]).to(device)
x[lookup['']]=0
def predict(data,with_goal=True):
    ids=[];bounds=[]
    for r in data:
        g=lookup[r['purpose'] if with_goal else '']
        for a,b,v in units(r['text']):
            ids.append((lookup[v],g));bounds.append((r['id'],a,b))
    pred=collections.defaultdict(list)
    for i in range(0,len(ids),2048):
        batch=torch.tensor(ids[i:i+2048],device=device)
        res=classify(model,cut,x[batch[:,0]],x[batch[:,1]])
        for (key,a,b),k in zip(bounds[i:i+2048],res):
            if k:pred[key].append((a,b,LABELS[k]))
    return pred
def rules(data):
    lines=''.join(json.dumps(r['text'])+'\n' for r in data)
    result=subprocess.run(['node','lab/baseline.cjs'],input=lines,capture_output=True,encoding='utf8',check=True)
    preds=[list(map(tuple,json.loads(s))) for s in result.stdout.splitlines()]
    assert len(preds)==len(data)
    return {r['id']:p for r,p in zip(data,preds)}
def ratio(a,b):return round(a/b,5) if b else None
def score(data,pred):
    tp=fp=fn=clean=fp_docs=pos=det=complete=overlap=0
    bylabel={l:[0,0,0] for l in LABELS[1:]}
    for r in data:
        gold={(h['start'],h['end'],h['label']) for h in r['findings']}
        got=set(pred.get(r['id'],[]))
        assert all(0<=a<b<=len(r['text']) for a,b,_ in got)
        tp+=len(gold&got);fp+=len(got-gold);fn+=len(gold-got)
        if gold:pos+=1;det+=bool(got);complete+=gold==got
        else:clean+=1;fp_docs+=bool(got)
        for i,col in enumerate((gold&got,got-gold,gold-got)):
            for a,b,l in col:bylabel[l][i]+=1
        for a,b,l in gold:overlap+=any(a<d and c<b and l==k for c,d,k in got)
    return dict(documents=len(data),tp=tp,fp=fp,fn=fn,precision=ratio(tp,tp+fp),recall=ratio(tp,tp+fn),f1=ratio(2*tp,2*tp+fp+fn),positive_docs=pos,detected_docs=det,exact_positive_docs=complete,clean_docs=clean,false_alarm_docs=fp_docs,overlap_recall=ratio(overlap,tp+fn),by_label_tp_fp_fn=bylabel)
data=known+field
preds=dict(model=predict(data),rules=rules(data),without_purpose=predict(known,False))
scores=dict(threshold=cut)
for tag,subset in [('synthetic',tests),('challenge',challenge),('challenge_de',challenge[::2]),('challenge_en',challenge[1::2])]:
    scores[tag]={k:score(subset,v) for k,v in preds.items()}
    for k,v in scores[tag].items():print(tag,k,v['f1'],v['precision'],v['recall'],v['false_alarm_docs'],'/',v['clean_docs'])
scores['unlabeled']={k:dict(documents=len(field),flagged=sum(bool(preds[k].get(x['id'])) for x in field),spans=sum(len(preds[k].get(x['id'],[])) for x in field)) for k in ['model','rules']}
print(scores['unlabeled'])
save(output/'challenge-predictions.jsonl',[dict(**r,model=preds['model'][r['id']],rules=preds['rules'][r['id']]) for r in challenge])
save(output/'public-flags.jsonl',[dict(repo=r['repo'],sha256=r['id'],model=preds['model'][r['id']],rules=preds['rules'][r['id']]) for r in field])
(output/'metrics.json').write_text(json.dumps(scores,indent=2),'utf8')
