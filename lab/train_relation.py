"""Train transferable purpose similarity features from neutral parallel examples.
Validation uses different topics in all languages and a single global threshold.
"""
import os,sys,collections
if '--cpu' in sys.argv:os.environ['CUDA_VISIBLE_DEVICES']='-1'
from align import *
from matched import aligned,part_rows
from safetensors.torch import load_file,save_file
from torch.nn.functional import binary_cross_entropy_with_logits as bce
from pi_sources import file_hash

C=Path('.cache/v3')
def inverse_noise(x,prior):
    d=x.double()
    d=d-d.mean(0)
    cov=(d.T@d)/len(d)
    values,U=torch.linalg.eigh(cov)
    return ((U*(1+values.clamp(min=0)/prior).rsqrt())@U.T).float()

def train(work=False):
    key='relation-work' if work else 'relation-matched'
    orig=lambda part:[r for r in rows(D/('alignment-'+part+'.jsonl')) if r['kind']!='background']
    tr=[orig('train'),list(aligned('train'))]
    va=[orig('dev'),list(aligned('dev'))]
    forms=part_rows('train')
    manifests=[D/'alignment-train.jsonl',D/'alignment-dev.jsonl',Path('dataset/matched-splits.json')]
    if work:
        from work_pairs import aligned as parallel,groups,MANIFEST
        tr.append(list(parallel('train')))
        va.append(list(parallel('dev')))
        forms.extend(row for _,records in groups('train') for row in records)
        manifests.append(MANIFEST)
    words=sorted(inputs([(r['text'],r['purpose']) for group in tr+va for r in group]))
    emb=dict(zip(words,vectors(words,'matched-align')))
    print('vocabulary',len(emb),'train',list(map(len,tr)),'dev',list(map(len,va)),flush=True)
    by_template=collections.defaultdict(list)
    by_language=collections.defaultdict(list)
    for r in forms:
        assert r['part']=='train'
        for i,s in enumerate(r['parts']):
            by_template[r['topic'],i].append(emb[s])
            by_language[r['language']].append(emb[s])
    residuals=torch.cat([torch.stack(v)-torch.stack(v).mean(0) for v in by_template.values()])
    language=torch.stack([torch.stack(v).mean(0) for v in by_language.values()])
    values=torch.stack([torch.stack(v).mean(0) for v in by_template.values()])
    torch.manual_seed(7161)
    net=ProjectedAlignment()
    base=Alignment()
    base.load_state_dict(load_file('model-v6/alignment.safetensors'))
    net.gate.load_state_dict(base.gate.state_dict())
    net.mean.copy_(base.mean)
    net.center.copy_(values.mean(0))
    net.residual.copy_(inverse_noise(residuals,.001))
    net.linguistic.copy_(inverse_noise(language,.0005))
    net.to(device)
    base.to(device)
    def materialize(recs):
        args=featurize([(row['text'],row['purpose']) for row in recs],emb)
        features=net.comparison(*args)
        y=torch.tensor([row['kind']=='unrelated' for row in recs],device=device,dtype=torch.float32)
        with torch.no_grad():control=base(*args)[1]
        return features,y,control
    trainset=[materialize(r) for r in tr]
    valid=[materialize(r) for r in va]
    x=torch.cat([row[0] for row in trainset])
    y=torch.cat([row[1] for row in trainset])
    net.bias.copy_(x.mean(0))
    net.scale.copy_(x.std(0).clamp(min=.055).reciprocal())
    x=(x-net.bias)*net.scale
    weight=[]
    for f,labels,c in trainset:
        nums=torch.bincount(labels.long(),minlength=2)
        weight.append((1./nums[labels.long()])*torch.where(labels.bool(),.38,.62))
    weight=torch.cat(weight)*(len(x)/len(trainset))
    thresholds=torch.arange(15,96,1,device=device)[None,:]/100
    def validate(inherited=False):
        records=[]
        for f,truth,prior in valid:
            prediction=prior if inherited else net.match((f-net.bias)*net.scale).flatten()
            mask=prediction[:,None].sigmoid()>=thresholds
            tp=(mask&truth.bool()[:,None]).sum(0)
            fp=mask.sum(0)-tp
            recall=tp/truth.sum()
            fpr=fp/(len(truth)-truth.sum())
            f1=2*tp/(truth.sum()+tp+fp)
            merit=.45*f1+.55*recall-.55*fpr-2.6*(fpr-.06).clamp(min=0)
            records.append(torch.stack([merit,recall,fpr,f1]))
        curve=torch.stack(records)
        objective=.40*curve[0,0]+.60*curve[1:,0].mean(0)
        idx=objective.argmax()
        return dict(score=float(objective[idx]),cut=round(float(thresholds[0,idx]),2),
                   by_group=[dict(zip(('merit','recall','fpr','f1'),r)) for r in curve[:,:,idx].tolist()])
    opt=torch.optim.AdamW(net.match.parameters(),lr=.004,weight_decay=.025)
    best=None;log=[]
    with torch.no_grad():previous=validate(True)
    print('baseline',previous,flush=True)
    for epoch in range(32):
        net.train()
        for batch in torch.randperm(len(x),device=device).split(256):
            preds=net.match(x[batch]).flatten()
            loss=(bce(preds,y[batch],reduction='none')*weight[batch]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():r=dict(epoch=epoch+1,**validate())
        log.append(r)
        if best is None or r['score']>best['score']:
            save_file(net.state_dict(),str(C/(key+'.safetensors')))
            best=r
        if epoch==20:
            for g in opt.param_groups:g['lr']=.001
    summary=dict(train=list(map(len,tr)),dev=list(map(len,va)),seed=7161,work=work,templates=len(by_template),
                 prior=previous,best=best,epochs=log,sources={p.as_posix():file_hash(p) for p in manifests})
    (C/(key+'.json')).write_text(json.dumps(summary,indent=2)+'\n','utf8')
    print('best',best,flush=True)
if __name__=='__main__':train('--work' in sys.argv)
