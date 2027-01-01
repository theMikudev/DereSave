"""Use phrase supervision and disjoint full-story validation for context resolution."""
import json,random,time,math,itertools
from reference_data import read,MANIFEST,STORE,file_hash
from encoder import torch,device
from references import ROLES,analyze,important,phrase
from role_encoder import RoleEncoder,tokenize,batches,collate
from train_references import metric

def train(seed=57088,run='related-b',layers=7,epochs=5):
    root=STORE/run;root.mkdir(exist_ok=True)
    if (root/'training.json').is_file():raise ValueError('Specify a new run')
    t0=time.monotonic()
    def log(*parts):
        with (root/'progress.log').open('a',encoding='utf8') as f:print(*parts,file=f)
        print(*parts,flush=True)
    tr,va=read('train'),read('dev')
    stories=read('dev',True)
    texts=[r['text'] for r in stories]
    structural=analyze(texts)
    words=set(r['text'] for r in va)
    for s,spans in zip(texts,structural,strict=True):words.update(important(s,spans))
    words=sorted(words);ids={w:i for i,w in enumerate(words)}
    tasks=[]
    for doc,spans in zip(stories,structural,strict=True):
        s=doc['text'];needed=important(s,spans)
        flags=[(a,ids[phrase(s,a)] if phrase(s,a) in needed else None) for a in spans]
        tasks.append((doc,flags))
    torch.manual_seed(seed);random.seed(seed)
    net=RoleEncoder(layers).to(device)
    bags=tokenize(net.tokenizer,tr,width=512,overlap=0)
    if any(len(x.blocks)!=1 for x in bags):raise ValueError('Multiple blocks')
    idx=torch.tensor([ids[r['text']] for r in va])
    gold=torch.tensor([ROLES.index(r['role']) for r in va])
    y=torch.tensor([ROLES.index(r['role']) for r in tr],device=device)
    counts=torch.bincount(y,minlength=len(ROLES))
    weight=(counts.float().mean()/counts.float()).pow(.6)
    active=[p for p in net.parameters() if p.requires_grad]
    opt=torch.optim.AdamW([{'params':[p for p in net.backbone.parameters() if p.requires_grad],'lr':.000023},
              {'params':net.head.parameters(),'lr':.00052}],weight_decay=.025,fused=device=='cuda')
    total=epochs*len(batches(bags,max_tokens=3072))
    warmup=max(1,int(.07*total))
    sch=torch.optim.lr_scheduler.LambdaLR(opt,lambda n:.07+.93*n/warmup if n<warmup else
                    .10+.90*.5*(1+math.cos(math.pi*min(1,(n-warmup)/(total-warmup)))))
    best=None;progress=[];n=0
    for epoch in range(1,epochs+1):
        net.train()
        for batch in batches(bags,shuffle=True,max_tokens=3072):
            x,mask,_,_=collate(batch,net.tokenizer.pad_token_id)
            truth=y[[r.index for r in batch]]
            opt.zero_grad(set_to_none=True)
            logits=net(x,mask)
            loss=torch.nn.functional.cross_entropy(logits,truth,weight=weight,label_smoothing=.018)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(active,1.)
            opt.step();sch.step();n+=1
            if not n%100:log('steps',n,'/',total,round(time.monotonic()-t0))
        net.eval()
        probs=net.features(None,words)
        values=[probs[w] for w in words]
        pred=torch.tensor(values)[idx].argmax(1)
        c=torch.bincount(gold*len(ROLES)+pred,minlength=len(ROLES)**2).view(len(ROLES),-1)
        f1=float((2*c.diag()/(c.sum(0)+c.sum(1)).clamp(min=1)).mean())
        choices=[]
        for role,move in itertools.product((.45,.55,.65,.76,.85,.92),(.49,.6,.72,.84,.92,.97)):
            setting=dict(role=role,move=move,stop=.47)
            score,record=metric(tasks,values,setting)
            merit=.77*score+.23*f1+.012*(role+move)
            choices.append(dict(merit=merit,settings=setting,macro_f1=f1,epoch=epoch,confusion=c.tolist(),story=record))
        entry=max(choices,key=lambda v:v['merit']);progress.append(entry)
        if best is None or entry['merit']>best['merit']:
            best=entry
            net.save(root/'mentions.safetensors')
        log(epoch,'role F1',f1,entry['settings'],entry['story'])
    details=dict(seed=seed,inputs=file_hash(MANIFEST),train=len(tr),dev=len(va),names=ROLES,layers=layers,
                 best=best,epochs=progress,seconds=time.monotonic()-t0)
    (root/'training.json').write_text(json.dumps(details,indent=2)+'\n','utf8')
    log('chosen',best['epoch'],best['settings'],best['story'])
if __name__=='__main__':train()
