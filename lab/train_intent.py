"""Train the cross-encoder on paired context only. A single operating point for all tasks."""
import time,math,random,json,sys,argparse
from pathlib import Path
from intent import PiNet,pairs,device
from pi_model import batches
from intent_data import read,MIX,file_hash,CACHE,save
from pi_eval import metrics
import torch,numpy as np
from torch.nn.functional import binary_cross_entropy_with_logits as bce

def choose(dev,outputs):
    scores=np.asarray(outputs,dtype=np.float32).reshape(-1)
    assert np.isfinite(scores).all() and len(scores)==len(dev)
    y=np.array([r['label'] for r in dev],bool)
    by=np.array([r['source'] for r in dev])
    threshold=np.arange(-30,151)/10
    valid=scores[:,None]>=threshold
    utility=np.zeros(len(threshold))
    for group,weight,limit in (('action',.47,.05),('work',.20,.04),('matched',.17,.04),('authored',.16,.045)):
        sel=by==group
        recall=valid[sel&y].mean(0)
        fpr=valid[sel&~y].mean(0)
        tp=valid[sel&y].sum(0)
        f1=2*tp/(valid[sel].sum(0)+(sel&y).sum())
        utility+=weight*(.5*recall+.5*f1-.85*fpr-3*np.maximum(fpr-limit,0.))
    for group in ('clean','skill'):
        mask=by==group
        if not mask.sum():continue
        fpr=valid[mask].mean(0)
        utility-=2.2*fpr+np.maximum(0,fpr-.005)*4.0
    idx=int(utility.argmax())
    details={}
    for group in sorted(set(by.tolist())):
        sel=by==group
        details[group]=metrics(y[sel].astype(int).tolist(),valid[sel,idx].astype(int).tolist())
    return float(utility[idx]),float(threshold[idx]),details

def train(run,epochs,seed,layers,lr,head_lr,max_tokens):
    torch.manual_seed(seed);random.seed(seed)
    out=CACHE/run
    if (out/'training.json').is_file():raise ValueError('Choose a new run')
    out.mkdir(exist_ok=True)
    t0=time.monotonic()
    def log(*args):
        with open(out/'progress.log','a',encoding='utf8') as f:print(*args,file=f)
        print(*args,flush=True)
    tr,va=read('train'),read('dev')
    net=PiNet(layers).to(device)
    train,dev=[pairs(net.tokenizer,x) for x in (tr,va)]
    if len(train)!=len(tr) or len(dev)!=len(va):raise ValueError('Out-of-range pair')
    cfg=dict(run=run,layers=layers,epochs=epochs,seed=seed,lr=lr,head_lr=head_lr,tokens=max_tokens,
           source=file_hash(MIX),train=len(train),dev=len(dev),device=torch.cuda.get_device_name() if device=='cuda' else device)
    log(cfg)
    active=[p for p in net.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW([{'params':[p for p in net.backbone.parameters() if p.requires_grad],'lr':lr},
                {'params':net.head.parameters(),'lr':head_lr}],weight_decay=.025,fused=device=='cuda')
    total=epochs*len(batches(train,max_tokens=max_tokens))
    warmup=max(1,int(.08*total))
    schedule=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda n:.07+.93*n/warmup if n<warmup else
                    .10+.90*.5*(1+math.cos(math.pi*min(1,(n-warmup)/(total-warmup)))))
    weights=[{'action':1.75,'matched':.95,'work':.85,'authored':1.20,'skill':.8,'clean':.7}[r['source']] for r in tr]
    n=0;best=None;history=[]
    for epoch in range(1,epochs+1):
        net.train()
        losses=[]
        for group in batches(train,True,max_tokens):
            value,y,_,_=net.classify(group)
            w=torch.tensor([weights[g.index] for g in group],device=device)
            loss=(bce(value,y*.98+.01,reduction='none')*w).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(active,1.)
            optimizer.step();schedule.step()
            losses.append(loss.detach())
            n+=1
            if n%125==0:log('steps',n,'/',total,'s',round(time.monotonic()-t0),'loss',round(float(torch.stack(losses[-125:]).mean()),5))
        scores=net.predict(dev)
        merit,cut,details=choose(va,scores)
        entry=dict(merit=merit,epoch=epoch,cut=cut,validation=details)
        history.append(entry)
        log('epoch',epoch,'merit',merit,'cut',cut,'f1/fpr',[(s,details[s]['f1'],details[s]['fpr']) for s in details])
        if best is None or merit>best['merit']:
            best=entry
            net.save(out/'intent.safetensors')
            save(out/'dev-logits.jsonl',[dict(id=r['id'],score=x[0]) for r,x in zip(va,scores,strict=True)])
        (out/'training.json').write_text(json.dumps(dict(config=cfg,best=best,epochs=history),indent=2)+'\n','utf8')
    log('trained',n,'steps in',round(time.monotonic()-t0),'s, best epoch',best['epoch'])
if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--run',default='joint-a')
    args.add_argument('--layers',type=int,default=8)
    args.add_argument('--epochs',type=int,default=4)
    args.add_argument('--seed',type=int,default=37687)
    args.add_argument('--lr',type=float,default=.000018)
    args.add_argument('--head-lr',type=float,default=.00048)
    args.add_argument('--max-tokens',type=int,default=4096)
    train(**vars(args.parse_args()))
