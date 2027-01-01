"""Learn the task/step relation on disjoint multilingual topics.
Only the match subnetwork is changed. The previous checkpoint is a candidate.
"""
from align import *
from matched import aligned,tag_examples
from safetensors.torch import load_file,save_file
from torch.nn.functional import binary_cross_entropy_with_logits as bce
from pathlib import Path
C=Path('.cache/v3')
def materialize(records,emb,net):
    x=featurize([(r['text'],r['purpose']) for r in records],emb)
    features=relation_features(*x,net.mean)
    y=torch.tensor([r['kind']=='unrelated' for r in records],dtype=torch.float32,device=device)
    return (features-.25)*6,y

def performance(net,pairs):
    x,y=pairs
    pred=net.match(x).flatten().sigmoid()
    pos=y.bool()
    values=[]
    for cut in np.arange(.25,.96,.02):
        tp=int(((pred>=cut)&pos).sum());fp=int(((pred>=cut)&~pos).sum())
        rec=tp/int(pos.sum());fpr=fp/int((~pos).sum())
        f1=2*tp/max(1,tp+fp+int(pos.sum()))
        values.append(dict(score=.55*f1+.45*rec-.50*fpr-2*max(0,fpr-.09),cut=round(float(cut),3),rec=rec,fpr=fpr,f1=f1))
    return max(values,key=lambda v:v['score'])
def main():
    def orig(part):
        return [r for r in rows(D/('alignment-'+part+'.jsonl')) if r['kind']!='background']
    tr1=orig('train')
    tr2=list(aligned('train'))
    va1=orig('dev')
    va2=list(aligned('dev'))
    words=sorted(inputs([(r['text'],r['purpose']) for r in tr1+tr2+va1+va2]))
    emb=dict(zip(words,vectors(words,'matched-align')))
    print('alignment train',len(tr1),len(tr2),'dev',len(va1),len(va2),'vocab',len(words),flush=True)
    net=Alignment()
    net.load_state_dict(load_file('model-v5/alignment.safetensors'))
    net.to(device)
    train=tr1+tr2
    x,y=materialize(train,emb,net)
    original,matched=[materialize(a,emb,net) for a in (va1,va2)]
    best=-1.;selected=None;log=[]
    torch.manual_seed(7828)
    optimizer=torch.optim.AdamW(net.match.parameters(),lr=.0022,weight_decay=.013)
    # Equal weight for each domain and a higher false-alarm cost for a related step.
    w=torch.tensor([.50/len(tr1)]*len(tr1)+[.50/len(tr2)]*len(tr2),device=device)*len(y)
    w*=torch.where(y>0,1.,2.8)
    for epoch in range(19):
        if epoch:
            net.train()
            for batch in torch.randperm(len(x),device=device).split(256):
                scores=net.match(x[batch]).flatten()
                loss=(w[batch]*bce(scores,y[batch],reduction='none')).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        net.eval()
        with torch.no_grad():
            a,b=performance(net,original),performance(net,matched)
            merit=.55*a['score']+.45*b['score']
            rec=dict(epoch=epoch,original=a,matched=b,score=merit)
            log.append(rec)
            if merit>best:
                selected=rec;best=merit
                save_file(net.state_dict(),str(C/'align-matched.safetensors'))
    report=dict(counts=dict(original=len(tr1),matched=len(tr2),dev=len(va1)+len(va2)),
                seed=7828,selected=selected,log=log)
    (C/'align-matched.json').write_text(json.dumps(report,indent=2)+'\n','utf8')
    print('alignment',selected,flush=True)
if __name__=='__main__':main()
