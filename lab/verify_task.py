"""Warm-start the original classifier as a compact independent verifier.
The fifth logit denotes a concrete task step prior to assignment checking.
"""
from encoder import *
from safetensors.torch import load_file,save_file
import random
from align_data import canonical
from collections import Counter
import math
C=Path('.cache/v3')
class Verifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(1153,192),nn.GELU(),nn.Dropout(.23),nn.Linear(192,64),nn.GELU(),nn.Linear(64,len(LABELS)))
    def forward(self,x):
        return self.net(torch.cat([x,x*0,x.abs(),x[:,:1]*0],1))
def dataset(dev,adapt=False):
    tag='dev' if dev else ('adapt' if adapt else 'train')
    mapping={}
    for s in rows(D/f'tags-{tag}.jsonl'):
        if s['source']=='complex':continue
        txt=canonical(s['text'])
        k=s['spans'][0][2] if s['spans'] else 0
        mapping[txt]=k
    return mapping
def main(adapt):
    train=dataset(False,adapt)
    dev=dataset(True)
    inp=sorted(set(train)|set(dev))
    assert not set(train)&set(dev)
    emb=dict(zip(inp,vectors(inp,'verify')))
    X,Y=[torch.stack([emb[s] for s in d]).to(device) for d in (train,dev)]
    y,yv=[torch.tensor(list(d.values()),device=device) for d in (train,dev)]
    print(Counter(train.values()),Counter(dev.values()),flush=True)
    stats=[]
    for seed,lr in ([(318,.0016)] if adapt else [(432,.0007),(712,.0016)]):
        random.seed(seed);torch.manual_seed(seed)
        m=Verifier()
        m.net.load_state_dict(load_file('model/yandere.safetensors'))
        m=m.to(device)
        opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=.01)
        log=[]
        best=-1
        counts=torch.bincount(y)
        weights=(counts/counts.min())**-.54
        for epoch in range(25):
            m.train()
            for batch in torch.randperm(len(X),device=device).split(192):
                loss=nn.functional.cross_entropy(m(X[batch]),y[batch],weight=weights,label_smoothing=.018)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            m.eval()
            with torch.no_grad():
                logits=m(Y)
                pred=logits.argmax(-1)
                ok=(pred==yv)
                risk=(yv>0)&(yv<5)
                detection=(pred>0)&(pred<5)
                accuracy=float(ok.float().mean())
                f1=float(2*(ok&risk).sum()/(risk.sum()+detection.sum()))
                hit=float(2*(ok&(yv==5)).sum()/((yv==5).sum()+(pred==5).sum()))
                errors=int((detection&~risk).sum())
                entry=dict(epoch=epoch+1,accuracy=accuracy,f1=f1,task=hit,false_alarm=errors)
                log.append(entry)
                score=.60*f1+.27*hit+.13*accuracy-.001*errors
                if score>best:
                    best=score
                    selected=entry
                    save_file(m.state_dict(),str(C/f'verify-{seed}.safetensors'))
        print(seed,selected,flush=True)
        stats.append(dict(seed=seed,lr=lr,log=log,selected=selected))
    (C/('verify-adapt.json' if adapt else 'verify-training.json')).write_text(json.dumps(stats,indent=2),'utf8')
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--adapt',action='store_true')
    main(parser.parse_args().adapt)
