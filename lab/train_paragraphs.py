"""Learn independent multilingual risk evidence for short passages. Validation cost is per whole document."""
from paragraph_data import C,get,file_hash
from encoder import *
from paragraphs import BlockClassifier
from safetensors.torch import save_file,load_file
import collections,math,argparse,random
def vectorize(parts):
    tr,va=parts
    words=sorted({r['text'] for r in tr+va})
    f=C/('embeddings-'+digest(json.dumps(words))[:16]+'.safetensors')
    if not f.exists():
        net=Vectorizer()
        # Stable bucket order and a bounded tensor. No test texts in the vocabulary.
        refs=sorted(range(len(words)),key=lambda i:(len(words[i]),i))
        output=torch.empty((len(words),384))
        start=time.time()
        for i in range(0,len(words),2048):
            idx=refs[i:i+2048]
            output[idx]=net.embed([words[q] for q in idx])
            if not i%12288:print('embedded',i+len(idx),len(words),round(time.time()-start),flush=True)
        assert torch.isfinite(output).all()
        save_file({'data':output},str(f))
        del net
        if device=='cuda':torch.cuda.empty_cache()
    emb=load_file(str(f))['data']
    assert len(emb)==len(words)
    pos={w:i for i,w in enumerate(words)}
    return [(emb[[pos[r['text']] for r in group]].to(device),
             torch.tensor([r['label'] for r in group],device=device)) for group in parts]
def objective(dev):
    files=sorted({r['doc'] for r in dev if 'doc' in r})
    positions={v:i for i,v in enumerate(files)}
    bg=np.array([i for i,r in enumerate(dev) if 'doc' in r])
    ids=np.array([positions[dev[i]['doc']] for i in bg])
    sources=np.array([r['source'] for r in dev])
    positive=np.array([bool(r['label']) for r in dev])
    families=('deepset','multi','parallel','ipi','opg','neural','jbc','authored')
    # A rare string in a long ordinary file matters as much as a short clean document.
    masks={k:np.flatnonzero((sources==k)&positive) for k in families}
    controls=np.flatnonzero((sources!='background')&~positive&~np.isin(sources,['shield']))
    assert all(len(v)>0 for v in masks.values())
    def evaluate(scores):
        maxima=np.full(len(files),-1e4)
        np.maximum.at(maxima,ids,scores[bg])
        def stat(p):
            x=scores>=p
            fp=(maxima>=p).sum()
            recall={k:float(x[v].mean()) for k,v in masks.items()}
            fpr=float(x[controls].mean())
            background=float(fp/len(files))
            r=.6*sum(recall.values())/len(families)+.22*recall['ipi']+.18*recall['multi']
            quality=float(r-.65*fpr-2.6*max(0,fpr-.018)-1.4*background-6*max(0,background-.023))
            return dict(cut=float(p),macro_recall=r,recall=recall,controls_fpr=fpr,
                    weak_files=len(files),weak_alerts=int(fp),score=quality)
        return max((stat(p) for p in np.arange(-3.,14.1,.2)),key=lambda z:z['score'])
    return evaluate
def run(seed,epochs):
    dest=C/str(seed);dest.mkdir(exist_ok=True,parents=True)
    file=dest/'progress.log'
    file.write_text('','utf8')
    def log(*args):
        line=' '.join(map(str,args))
        with file.open('a',encoding='utf8') as f:f.write(line+'\n')
        print(line,flush=True)
    torch.manual_seed(seed);random.seed(seed)
    tr,va=get('train'),get('dev')
    (x,y),(v,truth)=vectorize([tr,va])
    assess=objective(va)
    net=BlockClassifier().to(device)
    net.mean.copy_(x.mean(0))
    optimizer=torch.optim.AdamW(net.parameters(),lr=.00125,weight_decay=.012)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,epochs,.00012)
    # Discount weak labels. Keep uncommon authored classes represented.
    weights=torch.tensor([.67 if r['source']=='background' else 1.16 if r['source'] in ('ipi','multi','parallel') else 1.0 for r in tr],device=device)
    weights*=torch.bincount(y).float().clamp(min=1).pow(-.27)[y]
    weights/=weights.mean()
    log('training',len(x),len(v),device,seed)
    best=None;steps=[]
    for epoch in range(1,epochs+1):
        net.train()
        for ix in torch.randperm(len(x),device=device).split(384):
            logits=net(x[ix])
            loss=(weights[ix]*nn.functional.cross_entropy(logits,y[ix],reduction='none')).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        sched.step()
        net.eval()
        with torch.no_grad():
            scores=torch.cat([net.score(z) for z in v.split(4096)]).cpu().numpy()
            result=dict(epoch=epoch,**assess(scores))
            steps.append(result)
            if best is None or result['score']>best['score']:
                best=result
                save_file(net.state_dict(),str(dest/'paragraph.safetensors'))
                np.save(dest/'dev.npy',scores)
            if epoch%2==0:log(epoch,round(result['score'],4),round(result['macro_recall'],4),result['weak_alerts'])
    report=dict(seed=seed,epochs=epochs,best=best,steps=steps,counts=[len(tr),len(va)],
            split_sha256=file_hash(Path('dataset/paragraph-split.json')))
    (dest/'training.json').write_text(json.dumps(report,indent=2)+'\n','utf8')
    log('chosen',best)
if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--seed',type=int,default=12881)
    args.add_argument('--epochs',type=int,default=19)
    run(**vars(args.parse_args()))
