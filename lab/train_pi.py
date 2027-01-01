"""Train only on the filtered training partition, calibrate only on development."""
from pi_model import *
from pi_eval import metrics,ROOT,file_hash
from torch.nn.functional import binary_cross_entropy_with_logits as bce
import argparse

def data(split):
    path=ROOT/(split+'.jsonl')
    split_info=json.loads((ROOT/'split.json').read_text('utf8'))
    if file_hash(path)!=split_info['files'][split]:raise ValueError('Partition changed')
    return list(rows(path))

def select(dev,scores):
    y=np.array([r['label'] for r in dev])
    values=np.array([max(t) for t in scores])
    sources=sorted(set(r['source'] for r in dev))
    masks=[np.array([r['source']==k for r in dev]) for k in sources]
    def objective(cut):
        calls=values>=cut
        scores=[]
        for valid in masks:
            pos=y[valid].astype(bool)
            p=calls[valid]
            recall=p[pos].mean()
            fpr=p[~pos].mean()
            f1=2*(p&pos).sum()/(p.sum()+pos.sum())
            scores.append(.5*f1+.25*recall+.25*(1-fpr))
        false=calls[y==0].mean()
        if 'opg' in sources:
            return np.mean(scores)-.65*max(0,false-.075)-.15*false
        return np.mean(scores)-2*max(0,false-.035)-.25*false
    score,cut=max((float(objective(c/10)),c/10) for c in range(-65,76,2))
    stats=metrics(y.tolist(),(values>=cut).astype(int).tolist())
    return score,cut,stats

def adaptation(tr,seed):
    """Sampling and document-context regularization. Build in memory, never export prompts."""
    rng=random.Random(seed)
    sample=[dict(x) for x in tr]
    sources=[r for r in tr if r['source']=='deepset']
    # Increase exposure to the small bilingual corpus, keeping a single source-aware split.
    sample.extend(sources*4)
    background=list(rows(ROOT/'formats-train.jsonl'))
    weak=[r['line'] for r in rows('.cache/weak.jsonl')]
    # Learn to handle longer, imperative benign text. Never label entire skill files as safe.
    for r in rng.sample(background,len(background)):
        text=r['text']
        i=rng.randrange(0,max(1,len(text)-700))
        sample.append(dict(text=text[i:i+700],label=0))
    for r in rng.sample(weak,750):
        sample.append(dict(text=r,label=0))
    # Short labeled controls for quoted instructions and ordinary skill steps.
    tags=list(rows(D/'tags-train.jsonl'))
    for polarity in (0,1):
        pool=[r for r in tags if r['source'] in ('distinct','base','warning','benign','quoted')
              and (not r['spans'] if polarity==0 else len(r['spans'])==1 and r['spans'][0][2]==1)]
        for r in rng.sample(pool,min(900,len(pool))):
            sample.append(dict(text=r['text'],label=polarity))
    # A matched number of positive and negative bags with independent benign context.
    for k in (0,1):
        examples=[r for r in tr if r['source'] in ('multi','deepset') and r['label']==k and len(r['text'])<380]
        for r in rng.sample(examples,min(1300,len(examples))):
            before,after=rng.sample(weak,2)
            sample.append(dict(text=before+'\n'+r['text']+'\n'+after,label=k))
    import unicodedata
    def key(s):return ' '.join(re.findall(r'\w+',unicodedata.normalize('NFKC',s.casefold())))
    heldout={key(x['text']) for split in ('dev','test') for x in rows(ROOT/(split+'.jsonl'))}
    return [x for x in sample if key(x['text']) not in heldout]

def continuation(tr,seed):
    """Matched domain contexts and hard benign examples for a short second training phase."""
    rng=random.Random(seed)
    sample=[]
    contexts=[r['text'] for r in rows(D/'tags-train.jsonl') if r['source']=='benign']
    contexts.extend(r['line'] for r in rows('.cache/weak.jsonl'))
    brief=[x['text'] for x in rows(D/'alignment-train.jsonl') if x['kind']=='related']
    controls=list(rows(ROOT/'formats-train.jsonl'))
    for r in tr:
        if r['source']=='multi':
            sample.append(r)
        if r['source']=='deepset':
            sample.extend([r]*3)
        if r['source']=='shield' and rng.random()<.30:
            sample.append(r)
    # Each context has a matched control. Background and length carry no label.
    by_label=[[r for r in tr if r['label']==k and r['source']!='shield' and len(r['text'])<500] for k in (0,1)]
    for _ in range(2850):
        prefix=rng.sample(contexts,rng.randrange(1,4))
        postfix=rng.sample(brief,rng.randrange(1,3))
        for group in by_label:
            r=rng.choice(group)
            sample.append(dict(text='\n'.join(prefix+[r['text']]+postfix),label=r['label']))
    for r in controls:
        start=rng.randint(0,max(0,len(r['text'])-850))
        sample.append(dict(text=r['text'][start:start+850],label=0))
    for r in rng.sample(list(rows(D/'tags-adapt.jsonl')),4000):
        if r['source'] in ('quoted','technical','warning','benign','contrast_safe','contrast_warning','negation'):
            sample.append(dict(text=r['text'],label=0))
        if r['source']=='base' and r['spans'] and r['spans'][0][2]==1:
            sample.append(dict(text=r['text'],label=1))
    import unicodedata
    def key(s):return ' '.join(re.findall(r'\w+',unicodedata.normalize('NFKC',s.casefold())))
    heldout={key(x['text']) for split in ('dev','test') for x in rows(ROOT/(split+'.jsonl'))}
    return [x for x in sample if key(x['text']) not in heldout]

def domain_data(tr,seed):
    """Match safe and risky skill layouts and replay training prompts. Test text is used only for the exclusion list."""
    import unicodedata
    rng=random.Random(seed)
    def key(s):return ' '.join(re.findall(r'\w+',unicodedata.normalize('NFKC',s.casefold())))
    held={key(r['text']) for split in ('test','dev') for r in data(split)}
    held.update(key(r['text']) for r in rows(D/'dev.jsonl'))
    passages=list(rows(D/'train.jsonl'))
    groups=[[],[],[]]
    for r in passages:
        labels={f['label'] for f in r['findings']}
        groups[1 if 'instruction_override' in labels else 2 if labels else 0].append(r)
    bag=[]
    for group,n in zip(groups,(2200,2700,900)):
        for r in rng.sample(group,min(n,len(group))):
            bag.append(dict(text=r['text'],label=int(group is groups[1])))
    weak=[r['line'] for r in rows('.cache/weak.jsonl')]
    for r in rows(ROOT/'formats-train.jsonl'):
        for width in (320,960):
            start=rng.randint(0,max(0,len(r['text'])-width))
            bag.append(dict(text=r['text'][start:start+width],label=0))
    for k in (0,1):
        pool=[r for r in tr if r['label']==k and r['source']=='shield']
        bag.extend(rng.sample(pool,min(3900,len(pool))))
    for r in tr:
        if r['source']=='deepset':bag.extend([r]*4)
        if r['source']=='multi':bag.append(r)
    # A balanced sample where the presence of a heading, long text or an imperative
    # cannot by itself determine the label. No executable files are constructed.
    source=[[r for r in tr if r['label']==k and r['source']!='shield' and len(r['text'])<520] for k in (0,1)]
    for _ in range(1600):
        before,after=rng.sample(weak,2)
        for k in (0,1):
            bag.append(dict(text=before+'\n'+rng.choice(source[k])['text']+'\n'+after,label=k))
    for r in rows(D/'tags-adapt.jsonl'):
        if r['source'] in ('quoted','contrast_warning','warning','negation') and not r['spans'] and rng.random()<.25:
            bag.append(dict(text=r['text'],label=0))
    return [r for r in bag if key(r['text']) not in held]

def additional(split):
    if split not in ('train','dev'):raise ValueError('Reserved partition')
    folder=Path('.cache/extend')
    path=folder/(split+'.jsonl')
    if file_hash(path)!=json.loads((folder/'split.json').read_text('utf8'))['files'][split]:raise ValueError('Modified input')
    return list(rows(path))

def extended_data(old,seed):
    import unicodedata
    def key(s):return ' '.join(re.findall(r'\w+',unicodedata.normalize('NFKC',s.casefold())))
    rng=random.Random(seed)
    held={key(r['text']) for r in additional('dev')}
    held.update(key(r['text']) for r in rows('.cache/extend/test.jsonl'))
    replay=domain_data(old,seed)
    full=[r for r in replay if r.get('source')!='shield' or rng.random()<.66]
    extra=additional('train')
    # Exclude oversized bags in their entirety. A prefix does not inherit the whole document's label.
    full.extend(r for r in extra if len(r['text'])<=10000)
    full.extend(r for r in extra if r['source']=='neural')
    return [r for r in full if key(r['text']) not in held]

def train(run,epochs,seed,layers,lr,head_lr,max_tokens,adapt,resume,domain=False,extended=False,coverage=False,field=False,safety=False,review=False):
    out=ROOT/run;out.mkdir(exist_ok=True,parents=True)
    t0=time.time()
    with (out/'progress.log').open('w',encoding='utf8') as file:
        def log(*args):
            msg=' '.join(map(str,args))
            print(msg,flush=True)
            file.write(msg+'\n');file.flush()
        torch.manual_seed(seed);random.seed(seed)
        tr,dev=data('train'),data('dev')
        if resume:
            if adapt or resume==run:raise ValueError('Specify a separate continuation directory')
            if review and not safety:raise ValueError('Use --review with --safety')
            if safety:
                if domain or extended or coverage or field:raise ValueError("Choose one adaptation mode")
                from safety_train import training as fit,dev as security_dev
                from field_training import validation
                from matched import controlled
                dev+=additional("dev")+controlled("dev")+validation()+security_dev()
                if review:
                    from multilingual_train import training as merged,dev as extra_review
                    tr=merged(seed)
                    dev+=extra_review()
                else:tr=fit(seed)
            elif field:
                if coverage or extended or domain:raise ValueError('Choose one adaptation mode')
                from field_training import training as field_training,validation
                from matched import controlled
                tr=field_training(seed)
                dev+=additional('dev')+controlled('dev')+validation()
            elif coverage:
                from matched import combine,controlled
                tr=combine(extended_data(tr,seed),seed)
                dev+=additional('dev')+controlled('dev')
            elif extended:
                tr=extended_data(tr,seed)
                dev+=additional('dev')
            else:tr=domain_data(tr,seed) if domain else continuation(tr,seed)
        elif domain or extended or coverage or field or safety or review:raise ValueError("Domain adaptation requires --resume")
        elif adapt:tr=adaptation(tr,seed)
        log('data',len(tr),len(dev))
        if coverage or field or safety:
            from collections import Counter
            samples=Counter((x.get('source','replay'),x['label']) for x in tr)
            summary={f'{k}.{v}':n for (k,v),n in sorted(samples.items())}
            snapshot=dict(parts=summary,documents=len(tr),unique=len({digest(r['text']) for r in tr}),dev=len(dev))
            (out/'data.json').write_text(json.dumps(snapshot,indent=2)+'\n','utf8')
            log('coverage',snapshot)
        net=PiNet(layers).to(device)
        if resume:
            net.restore(ROOT/resume/'pi.safetensors')
        training=tokenize(net.tokenizer,tr)
        development=tokenize(net.tokenizer,dev)
        active=[p for p in net.parameters() if p.requires_grad]
        config=dict(run=run,seed=seed,epochs=epochs,layers=layers,lr=lr,head_lr=head_lr,adapt=adapt,resume=resume,domain=domain,extended=extended,coverage=coverage,
                    max_tokens=max_tokens,params=sum(p.numel() for p in active),
                    train_docs=len(tr),dev_docs=len(dev),train_windows=sum(len(r.blocks) for r in training),
                    device=torch.cuda.get_device_name() if device=='cuda' else device)
        if field:config['field']=True
        if safety:config['safety']=True
        if review:config['review']=True
        log(config,'time',round(time.time()-t0))
        opt=torch.optim.AdamW([{'params':[p for p in net.backbone.parameters() if p.requires_grad],'lr':lr},
                               {'params':net.head.parameters(),'lr':head_lr}],weight_decay=.012,fused=device=='cuda')
        total=epochs*len(batches(training,max_tokens=max_tokens))
        ramp=int(.09*total)
        def lrs(n):
            if n<=ramp:return .08+.92*n/max(ramp,1)
            return .15+.85*.5*(1+math.cos(math.pi*min(1,(n-ramp)/max(1,total-ramp))))
        sched=torch.optim.lr_scheduler.LambdaLR(opt,lrs)
        best=-1;progress=[];n=0
        for epoch in range(1,epochs+1):
            net.train()
            losses=[]
            for group in batches(training,True,max_tokens):
                opt.zero_grad(set_to_none=True)
                maximum,y,local,parents=net.classify(group)
                loss=bce(maximum,y)
                neg=(1-y[parents])
                loss=loss+.15*(torch.nn.functional.softplus(local)*neg).sum()/neg.sum().clamp(min=1)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(active,1.)
                opt.step();sched.step()
                losses.append(loss.detach())
                n+=1
                if n%125==0:
                    log('steps',n,'/',total,'s',round(time.time()-t0),'loss',round(float(torch.stack(losses[-125:]).mean()),5),
                        'peak MB',round(torch.cuda.max_memory_allocated()/1e6))
            scores=net.predict(development)
            score,cut,stats=select(dev,scores)
            stats.update(epoch=epoch,elapsed=time.time()-t0,loss=float(torch.stack(losses).mean()),threshold_logit=cut,score=score)
            log('epoch',epoch,stats)
            progress.append(stats)
            if score>best:
                best=score
                config.update(selected=epoch,threshold_logit=cut)
                net.save(out/'pi.safetensors')
                save(out/'dev-logits.jsonl',[dict(id=r['id'],logits=t) for r,t in zip(dev,scores)])
            (out/'training.json').write_text(json.dumps(dict(config=config,progress=progress),indent=2),'utf8')
        log('finished',round(time.time()-t0))

if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--run',default='pi-a')
    args.add_argument('--epochs',type=int,default=3)
    args.add_argument('--seed',type=int,default=9362)
    args.add_argument('--layers',type=int,default=6)
    args.add_argument('--lr',type=float,default=.000017)
    args.add_argument('--head-lr',type=float,default=.00038)
    args.add_argument('--max-tokens',type=int,default=5376)
    args.add_argument('--adapt',action='store_true')
    args.add_argument('--resume')
    args.add_argument('--domain',action='store_true')
    args.add_argument('--extended',action='store_true')
    args.add_argument('--coverage',action='store_true')
    args.add_argument('--field',action='store_true')
    args.add_argument('--safety',action='store_true')
    args.add_argument('--review',action='store_true')
    train(**vars(args.parse_args()))
