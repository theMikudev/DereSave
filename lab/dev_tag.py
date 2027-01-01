"""Dev-only diagnostics for token models. Evaluation inputs are not read here."""
from train_spans import *
import sys

def materialize():
    dev=list(rows(D/'tags-dev.jsonl'))
    item={}
    for r in rows(D/'dev.jsonl'):
        labels={(h['start'],h['end']):LABELS.index(h['label']) for h in r['findings']}
        for a,b,s in chunks(r['text']):
            k=labels.get((a,b),0)
            if s not in item or k:
                item[s]=dict(text=s,spans=[[0,b-a,k]] if k else [],source='synthetic',language=r['language'])
    return dev,list(item.values())

def evaluate_tagger(run):
    meta=json.loads((C/run/'training.json').read_text('utf8'))['config']
    net=SpanNet(meta['layers'],meta.get('recurrent',False))
    net.restore(C/run/'tagger.safetensors')
    net.to(device)
    for name,data in zip(['novel','synthetic'],materialize()):
        guess=net.tag([r['text'] for r in data])
        save(C/run/(name+'.jsonl'),[dict(**r,pred=p) for r,p in zip(data,guess)])
        for cut in [0,.5,.75,.9,.95]:
            s=evaluate(data,guess,cut)
            print(name,cut,{k:s[k]['f1'] for k in ['risk','action']},'FP',s['risk']['fp'],'clean',s['risk']['false'])
        for idx in range(1,6):
            subset=[(r,p) for r,p in zip(data,guess) if any(k==idx for _,_,k in r['spans'])]
            total=sum(k==idx for r,p in subset for _,_,k in r['spans'])
            hits=sum(k==idx and [a,b,k] in r['spans'] for r,p in subset for a,b,k,q in p)
            print(LABELS[idx],hits,'/',total)
if __name__=='__main__':
    for run in sys.argv[1:]:
        print(run)
        evaluate_tagger(run)
