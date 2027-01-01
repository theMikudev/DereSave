"""Supervised fine tuning of a BIO tagger. No test or challenge inputs."""
from semantics import *
from collections import defaultdict, Counter
import argparse,random,math
from pathlib import Path
C=Path('.cache/v3')

def evaluate(rows,guess,cut=.0):
    groups=defaultdict(Counter)
    for row,pred in zip(rows,guess,strict=True):
        truth=set(map(tuple,row['spans']))
        got={(a,b,k) for a,b,k,q in pred if q>=cut}
        for name,filt in [('risk',lambda k:k<5),('action',lambda k:k==5),('all',lambda k:True),
                          (row['source'],lambda k:True)]:
            true={t for t in truth if filt(t[2])}
            found={t for t in got if filt(t[2])}
            groups[name].update(tp=len(true&found),fp=len(found-true),fn=len(true-found),
                                exact=int(true==found),n=1,clean=int(not true),false=int(not true and bool(found)))
    for g in groups.values():
        g['f1']=round(2*g['tp']/max(1,2*g['tp']+g['fp']+g['fn']),6)
    return dict(groups)

def train(run,epochs,seed,layers,lr,head_lr,batch_size,subset,recurrent,adapt,matched=False,resume=None,work=False,references=False):
    folder=C/run
    folder.mkdir(exist_ok=True,parents=True)
    file=folder/'progress.log'
    def log(*args):
        msg=' '.join(map(str,args))
        print(msg,flush=True)
        with file.open('a',encoding='utf8') as f:f.write(msg+'\n')
    random.seed(seed);torch.manual_seed(seed)
    t0=time.time()
    tr=list(rows(D/('tags-adapt.jsonl' if adapt else 'tags-train.jsonl')))
    dev=list(rows(D/'tags-dev.jsonl'))
    if work and not matched:raise ValueError('Work records require the matched comparison')
    if matched:
        from matched import tag_examples,key
        held={key(r['text']) for r in dev}
        newtrain=list(tag_examples('train'))
        newdev=list(tag_examples('dev'))
        if work:
            from work_pairs import actions
            newtrain+=list(actions('train'))
            newdev+=list(actions('dev'))
        held.update(key(r['text']) for r in newdev)
        seen=set()
        train=[]
        for r in tr+newtrain:
            k=key(r['text'])
            if k not in held and k not in seen:
                seen.add(k)
                train.append(r)
        tr=train
        dev+=newdev
        log('matched train',sum(r['source']=='matched_step' for r in tr),'dev',len(newdev))
        if work:log('work train',sum(r['source']=='work_step' for r in tr),'dev',sum(r['source']=='work_step' for r in newdev))
    if references:
        from reference_data import read,MANIFEST,file_hash,clean
        if not work or not matched or not resume:raise ValueError('Reference controls require the multilingual run')
        if (folder/'training.json').is_file():raise FileExistsError('Refusing to overwrite an existing checkpoint')
        def controls(part):
            for r in read(part):
                if r['lang']=='und':continue
                # An isolated reference has no unambiguous risk without its antecedent.
                # Ordinary commands stay task steps. Assertions and denials are not actions.
                t=r['text']
                yield dict(text=t,spans=[[0,len(t),5]] if r['role']=='action' else [],source='reference_'+r['role'])
        fresh=list(controls('dev'))
        seen={clean(r['text']) for r in tr+dev+fresh}
        seen.update(clean(r['text']) for r in read('test'))
        role_controls=0
        for r in controls('train'):
            key=clean(r['text'])
            if key in seen:continue
            tr.append(r);seen.add(key);role_controls+=1
        dev+=fresh
        log('role controls',role_controls,'development',len(fresh))
    if subset:tr=tr[:subset]
    net=SpanNet(layers,recurrent).to(device)
    net.international=matched
    if resume:
        if resume==run:raise ValueError("Use a new run")
        net.restore(C/resume/'tagger.safetensors')
    def tokenize(data):
        return windows(net.tokenizer,[r['text'] for r in data],[r['spans'] for r in data])
    tw=tokenize(tr)
    dw=tokenize(dev)
    trainable=[w for w in net.parameters() if w.requires_grad]
    params=sum(p.numel() for p in trainable)
    log('model',device,'params',params,'rows',len(tr),'windows',len(tw),'seconds',round(time.time()-t0))
    optimizer=torch.optim.AdamW([{'params':[p for p in net.backbone.parameters() if p.requires_grad],'lr':lr},
                                 {'params':net.head.parameters(),'lr':head_lr}],weight_decay=.012,fused=device=='cuda')
    batches=[]
    bins=defaultdict(list)
    for w in tw:bins[(len(w.ids)+7)//8].append(w)
    for bucket,items in bins.items():
        limit=min(batch_size,max(8,4096//(8*bucket)))
        batches.append((items,limit))
    total=epochs*sum(math.ceil(len(items)/limit) for items,limit in batches)
    warm=int(total*.075)
    def lr_scale(n):
        if n<warm:return .1+.9*n/max(warm,1)
        return .12+.88*.5*(1+math.cos(math.pi*(n-warm)/max(1,total-warm)))
    sched=torch.optim.lr_scheduler.LambdaLR(optimizer,lr_scale)
    weight=torch.tensor([.82]+[1.65,1.0]*5,device=device)
    best=-1;progress=[];n=0
    config=dict(seed=seed,layers=layers,epochs=epochs,batch=batch_size,params=params,lr=lr,head_lr=head_lr,subset=subset,recurrent=recurrent,adapt=adapt,matched=matched,resume=resume)
    if work:config['work']=True
    if references:config.update(roles=role_controls,inputs=file_hash(MANIFEST))
    for ep in range(1,epochs+1):
        net.train()
        order=[]
        for items,limit in batches:
            random.shuffle(items)
            order.extend(items[j:j+limit] for j in range(0,len(items),limit))
        random.shuffle(order)
        losses=[]
        for batch in order:
            ids,mask,gold=collate(batch,net.tokenizer.pad_token_id)
            value=net(ids,mask)
            loss=cross_entropy(value.flatten(0,1),gold.flatten(),weight=weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable,1.)
            optimizer.step()
            sched.step()
            losses.append(loss.detach())
            n+=1
            if n%200==0:log('steps',n,'/',total,'s',round(time.time()-t0),'loss',round(float(torch.stack(losses[-200:]).mean()),5))
        guess=net.tag([r['text'] for r in dev],dw)
        stats=evaluate(dev,guess)
        score=.75*stats['risk']['f1']+.25*stats['action']['f1']
        if matched:
            initial=[(r,p) for r,p in zip(dev,guess) if r['source'] not in ('matched_step','work_step') and not r['source'].startswith('reference_')]
            orig=evaluate(*zip(*initial))
            score=.59*orig['risk']['f1']+.20*orig['action']['f1']+.21*stats['matched_step']['f1']
            if work:score=.6*orig['risk']['f1']+.18*orig['action']['f1']+.11*stats['matched_step']['f1']+.11*stats['work_step']['f1']
            stats['original_action']=orig['action']
            if references:
                select=[(r,p) for r,p in zip(dev,guess) if r['source'].startswith('reference_')]
                ref=evaluate(*zip(*select))
                fpr=ref['risk']['false']/max(1,ref['risk']['clean'])
                score=.90*score+.10*ref['action']['f1']-1.6*fpr
                log('descriptions false alarms',round(fpr,5),'action',ref['action']['f1'])
        summary=dict(epoch=ep,loss=float(torch.stack(losses).mean()),elapsed=time.time()-t0,stats=stats,score=score)
        progress.append(summary)
        log('epoch',ep,'risk F1',stats['risk']['f1'],'action F1',stats['action']['f1'],'risk alerts',stats['risk']['false'],
            'of',stats['risk']['clean'],'seconds',round(time.time()-t0))
        if score>best:
            best=score
            net.save(folder/'tagger.safetensors')
            config['selected_epoch']=ep
            save(folder/'validation.jsonl',[dict(**r,pred=p) for r,p in zip(dev,guess)])
        report=dict(config=config,progress=progress,training_windows=len(tw),validation_windows=len(dw),
                    peak_vram=int(torch.cuda.max_memory_allocated() if device=='cuda' else 0))
        (folder/'training.json').write_text(json.dumps(report,indent=2),'utf8')
    log('done',round(time.time()-t0))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--run',default='span-a')
    p.add_argument('--epochs',type=int,default=5)
    p.add_argument('--seed',type=int,default=519)
    p.add_argument('--layers',type=int,default=4)
    p.add_argument('--lr',type=float,default=3.0e-5)
    p.add_argument('--head-lr',type=float,default=.001)
    p.add_argument('--batch-size',type=int,default=112)
    p.add_argument('--subset',type=int,default=0)
    p.add_argument('--recurrent',action='store_true')
    p.add_argument('--adapt',action='store_true')
    p.add_argument('--matched',action='store_true')
    p.add_argument('--resume')
    p.add_argument('--work',action='store_true')
    p.add_argument('--references',action='store_true')
    train(**vars(p.parse_args()))
