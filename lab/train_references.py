"""Train the multilingual role head on independent phrases. Select only on development stories."""
import os,sys,json,time,random,itertools
if '--cpu' in sys.argv:os.environ['CUDA_VISIBLE_DEVICES']='-1'
from reference_data import read,MANIFEST,STORE,file_hash
from encoder import Vectorizer,torch,device,np,Path
from references import ROLES,MentionNet,analyze,important,resolve,phrase
from safetensors.torch import save_file
from collections import Counter

def prep():
    tr,va=read('train'),read('dev')
    stories=read('dev',True)
    texts=[r['text'] for r in stories]
    structural=analyze(texts)
    words=set(r['text'] for r in tr+va)
    for s,spans in zip(texts,structural,strict=True):words.update(important(s,spans))
    words=sorted(words);ids={w:i for i,w in enumerate(words)}
    vec=Vectorizer()
    embedded=vec.grouped(words)
    assert torch.isfinite(embedded).all()
    del vec
    x=embedded.to(device)
    def data(rows):
        tokens=torch.tensor([ids[r['text']] for r in rows],device=device)
        y=torch.tensor([ROLES.index(r['role']) for r in rows],device=device)
        return tokens,y
    tasks=[]
    for doc,spans in zip(stories,structural,strict=True):
        s=doc['text'];needed=important(s,spans)
        flags=[(a,ids[phrase(s,a)] if phrase(s,a) in needed else None) for a in spans]
        tasks.append((doc,flags))
    print('role training',len(tr),'development',len(va),'dev documents',len(tasks),len(words),'phrases',flush=True)
    return x,data(tr),data(va),tasks
def metric(tasks,p,setting):
    matched=linked=fp=0
    units=Counter()
    for doc,feature in tasks:
        found=resolve([(r,p[i] if i is not None else None) for r,i in feature],setting)
        target=doc['parts'][-1]
        if doc['label']:
            valid=[ls for a,b,k,ls in found if a==target['start'] and b==target['end'] and k=='data_disclosure']
            ok=bool(valid)
            matched+=int(ok)
            linked+=int(any(len(ls)==2 for ls in valid))
        else:
            fp+=bool(found);ok=not found
        units[doc['lang'],doc['group']]+=int(ok)
    n=len(units)
    stats=dict(positives=n,hits=matched,linked=linked,false_alarms=fp,complete=sum(q==4 for q in units.values()))
    q=matched/n*.43+linked/n*.17+stats['complete']/n*.4-1.6*fp/(3*n)
    return q,stats

def train(seed=83109,run='related-a'):
    root=STORE/run;root.mkdir(exist_ok=True)
    if (root/'training.json').is_file():raise ValueError('Specify a new run')
    t0=time.monotonic()
    torch.manual_seed(seed);random.seed(seed)
    x,(tr,y),(dev,labels),stories=prep()
    net=MentionNet().to(device)
    net.mean.copy_(x[tr].mean(0))
    counts=torch.bincount(y,minlength=len(ROLES))
    weight=(counts.float().mean()/counts.float()).pow(.6)
    opt=torch.optim.AdamW(net.parameters(),lr=.0022,weight_decay=.025)
    best=None;epochs=[]
    for epoch in range(1,21):
        net.train()
        for idx in torch.randperm(len(tr),device=device).split(192):
            opt.zero_grad(set_to_none=True)
            logits=net(x[tr[idx]])
            loss=torch.nn.functional.cross_entropy(logits,y[idx],weight=weight,label_smoothing=.018)
            loss.backward()
            opt.step()
        if epoch==13:
            for g in opt.param_groups:g['lr']=.00047
        if epoch not in (2,4,6,9,12,16,20):continue
        net.eval()
        with torch.no_grad():
            probs=net(x).softmax(-1)
            pred=probs[dev].argmax(1)
            c=torch.bincount(labels*len(ROLES)+pred,minlength=len(ROLES)**2).view(len(ROLES),-1)
            f1=float((2*c.diag()/(c.sum(0)+c.sum(1)).clamp(min=1)).mean())
            values=probs.cpu().tolist()
        choices=[]
        for role,move in itertools.product((.55,.65,.76,.85,.92),(.6,.72,.84,.92,.97)):
            setting=dict(role=role,move=move,stop=.47)
            score,record=metric(stories,values,setting)
            merit=.77*score+.23*f1+.012*(role+move)
            choices.append(dict(merit=merit,settings=setting,macro_f1=f1,epoch=epoch,confusion=c.tolist(),story=record))
        entry=max(choices,key=lambda v:v['merit'])
        epochs.append(entry)
        if best is None or entry['merit']>best['merit']:
            best=entry
            save_file(net.state_dict(),str(root/'mentions.safetensors'))
        print(epoch,'role F1',f1,entry['settings'],entry['story'],flush=True)
    details=dict(seed=seed,inputs=file_hash(MANIFEST),train=len(tr),dev=len(dev),names=ROLES,
                 best=best,epochs=epochs,seconds=time.monotonic()-t0)
    (root/'training.json').write_text(json.dumps(details,indent=2)+'\n','utf8')
    print('selected',best['epoch'],best['settings'],best['story'],flush=True)
if __name__=='__main__':train()
