"""Select the alignment heads on held-out topics only."""
from align import *
from safetensors.torch import save_file
from torch.nn.functional import binary_cross_entropy_with_logits as bce
import random
from pathlib import Path
C=Path('.cache/v3')
C.mkdir(exist_ok=True)
t0=time.time()
train,dev=[list(rows(D/('alignment-'+part+'.jsonl'))) for part in ('train','dev')]
words=sorted(inputs([(r['text'],r['purpose']) for r in train+dev]))
print('Vectorizing',len(words),'texts...',flush=True)
vec=vectors(words,'alignment')
emb=dict(zip(words,vec))
def materialize(data):
    pairs=[(r['text'],r['purpose']) for r in data]
    goal=torch.tensor([int(r['kind']=='unrelated') for r in data],device=device)
    gate=torch.tensor([int(r['kind']!='background') for r in data],device=device)
    return featurize(pairs,emb),gate.float(),goal.float()
X,g,y=materialize(train)
A,b,c=materialize(dev)
print('Embedded',time.time()-t0,flush=True)
def train_run(seed):
    torch.manual_seed(seed)
    net=Alignment().to(device)
    net.mean.copy_(X[0].mean(0))
    optimizer=torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.025)
    best=(-1,None)
    log=[]
    pos=torch.where(g==1)[0]
    bg=torch.where(g==0)[0]
    # Sample topical and non-topical clauses equally.
    for epoch in range(25):
        net.train()
        order=torch.cat([pos,bg[torch.randperm(len(bg),device=device)[:len(pos)]]])
        for batch in order[torch.randperm(len(order),device=device)].split(384):
            pg,pc=net(*(a[batch] for a in X))
            loss=bce(pg,g[batch])+((bce(pc,y[batch],reduction='none')*(1+2.8*(1-y[batch])))*g[batch]).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        net.eval()
        with torch.no_grad():
            p,q=net(*A)
            likelihood=p.sigmoid()*q.sigmoid()
            val=[]
            for cut in [.12,.2,.3,.4,.5,.6,.7,.8,.9,.95]:
                mask=likelihood>=cut
                tp=int((mask&(c>0)).sum());fp=int((mask&(c==0)).sum())
                tpr=tp/int(c.sum());tnr=1-fp/int((c==0).sum())
                score=.47*tpr+.53*tnr
                val.append((score,cut,tpr,tnr))
            score,cut,tpr,tnr=max(val)
            log.append(dict(epoch=epoch+1,score=score,cut=cut,tpr=tpr,tnr=tnr))
            if score>best[0]:
                best=score,log[-1]
                save_file(net.state_dict(),str(C/f'align-{seed}.safetensors'))
    print(seed,best[1],flush=True)
    return dict(seed=seed,selected=best[1],epochs=log)
if __name__=='__main__':
    logs=[train_run(seed) for seed in [271,904,6349]]
    report={'runs':logs,'train':len(train),'dev':len(dev),'seconds':time.time()-t0}
    (C/'align-training.json').write_text(json.dumps(report,indent=2),'utf8')
    print('seconds',report['seconds'])
