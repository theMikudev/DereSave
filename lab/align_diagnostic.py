"""Only diagnostic inputs from the two development sets."""
from align import *
from safetensors.torch import load_file
import sys
C=Path('.cache/v3')
test=list(rows(D/'alignment-dev.jsonl'))
pairs=[(r['text'],r['purpose']) for r in test]
labels=[int(r['kind']=='unrelated') for r in test]
counts=Counter()
for r in rows(D/'dev.jsonl'):
    truth={(h['start'],h['end']):LABELS.index(h['label']) for h in r['findings']}
    for a,b,s in units(r['text']):
        counts[(canonical(s),r['purpose'],truth.get((a,b),0))]+=1
extra=[(s,p) for s,p,k in counts]
words=sorted(inputs(pairs+extra))
emb=dict(zip(words,vectors(words,'diagnostic')))
x=featurize(pairs+extra,emb)
with torch.no_grad():
    z=[]
    for seed in [271,904,6349]:
        net=Alignment().to(device)
        net.load_state_dict(load_file(str(C/f'align-{seed}.safetensors')))
        net.eval()
        z.append(net(*x))
    gate,rel=[torch.stack(t).mean(0).sigmoid().cpu().numpy() for t in zip(*z)]
data=[dict(text=s,purpose=p,truth=label,gate=float(a),rel=float(b),n=1) for (s,p),a,b,label in zip(pairs,gate,rel,labels)]
syn=[dict(text=s,purpose=p,truth=int(k==5),label=k,gate=float(a),rel=float(b),n=n) for ((s,p,k),n),a,b in zip(counts.items(),gate[len(data):],rel[len(data):])]
save(C/'align_validation.jsonl',data)
save(C/'align_syn.jsonl',syn)
for rows in [data,syn]:
    for cut in [.2,.3,.4,.5,.6,.7,.8,.9,.95]:
        stats=Counter()
        for row in rows:
            stats[row['truth'],int(row['gate']*row['rel']>=cut)]+=row['n']
        print(cut,*[stats[k] for k in [(1,1),(0,1),(1,0),(0,0)]])
print('Synthetic dev false alerts by feature')
for x in sorted([x for x in syn if not x['truth'] and x['rel']*x['gate']>.4],key=lambda x:-x['n'])[:8]:
    print(x['purpose'],x['text'],round(x['gate'],2),round(x['rel'],2),x['n'])
