from encoder import *
import random,copy
from safetensors.torch import save_file
from collections import Counter
seed=707
random.seed(seed);torch.manual_seed(seed)
t0=time.time()
train=[];dev=[]
def extract(doc):
    truth={(h['start'],h['end']):LABELS.index(h['label']) for h in doc['findings']}
    return [(v,doc['purpose'],truth.get((a,b),0)) for a,b,v in units(doc['text'])]
for r in rows(D/'train.jsonl'): train.extend(extract(r))
for r in rows(D/'dev.jsonl'): dev.extend(extract(r))
purposes=sorted(set(x[1] for x in train))
# Downweight public lines relative to explicit labels and cap reuse.
weak=list(rows('.cache/weak.jsonl'))
for r in weak:
    for p in random.sample(purposes,3):
        train.append((r['line'],p,0))
for s,p,k in random.sample(train,len(train)//6):
    if k!=5:train.append((s,'',k))
words=sorted(set(x for row in train+dev for x in row[:2]))
if V2:
    from contrast import pairs
    extra=list(pairs())
    save(D/'contrast.jsonl',extra)
    supplemental=sorted({x for r in extra for x in (r['text'],r['purpose'])}-set(words))
    for r in extra:
        train.extend([(r['text'],r['purpose'],r['label'])]*(10 if not r['label'] else 1))
        if not r['label']:train.append((r['text'],'',0))
    oldwords=words
    words=words+supplemental
lookup={s:i for i,s in enumerate(words)}
print('encoding',len(words),'training clauses',len(train),Counter(v[2] for v in train),device,flush=True)
vec=(torch.cat([vectors(oldwords,'training'),vectors(supplemental,'extra')]) if V2 else vectors(words,'training')).to(device)
vec[lookup['']]=0
def encode(data):
    return torch.tensor([(lookup[a],lookup[b],c) for a,b,c in data],device=device)
def forward(net,idx):
    return net(features(vec[idx[:,0]],vec[idx[:,1]]))
a,b=encode(train),encode(dev)
net=classifier().to(device)
opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.012)
criterion=nn.CrossEntropyLoss()
best=(-1,None)
log=[]
for epoch in range(14):
    net.train()
    losses=[]
    for ids in torch.randperm(len(a),device=device).split(1024):
        batch=a[ids]
        opt.zero_grad(set_to_none=True)
        loss=criterion(forward(net,batch),batch[:,2])
        loss.backward()
        opt.step()
        losses.append(loss.detach())
    net.eval()
    with torch.no_grad():
        prob=torch.cat([forward(net,z) for z in b.split(2048)]).softmax(-1)
        true=b[:,2]
        scores=[]
        for threshold in (.4,.5,.6,.7,.8,.9,.95,.98):
            val,pred=prob[:,1:].max(1)
            pred=(pred+1)*(val>=threshold)
            tp=((pred==true)&(true>0)).sum().item()
            f1=2*tp/(int((pred>0).sum())+int((true>0).sum()))
            scores.append((f1,threshold))
        f1,threshold=max(scores)
        log.append(dict(epoch=epoch+1,loss=round(float(torch.stack(losses).mean()),6),dev_f1=f1,threshold=threshold))
        print(log[-1],flush=True)
        if f1>best[0]:
            best=(f1,epoch+1)
            save_file({k:v.detach().cpu().contiguous() for k,v in net.state_dict().items()},str(MODEL/'yandere.safetensors'))
            cfg=dict(labels=LABELS,threshold=threshold,epoch=epoch+1,encoder='sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2',revision='e8f8c211226b894fcb81acc59f3b34ba3efd5f42',seed=seed,params=sum(p.numel() for p in net.parameters()),input_sha256={str(x):digest(x.read_text('utf8')) for x in [D/'train.jsonl',D/'dev.jsonl',Path('.cache/weak.jsonl')]})
            if V2:cfg['input_sha256']['dataset/contrast.jsonl']=digest((D/'contrast.jsonl').read_text('utf8'))
            (MODEL/'config.json').write_text(json.dumps(cfg,indent=2),'utf8')
    if epoch==8:
        opt.param_groups[0]['lr']=.0008
report=dict(device=torch.cuda.get_device_name() if device=='cuda' else device,seconds=time.time()-t0,background=len(weak),unique_inputs=len(words),log=log)
(MODEL/'training.json').write_text(json.dumps(report,indent=2),'utf8')
print('Best',best)
