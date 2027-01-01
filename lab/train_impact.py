"""Fit a passage scorer to static effects using multiple-instance supervision."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import json,sys,random,numpy as np
from collections import Counter
from impact import *
from impact_data import ROOT,META,file_hash,Path,rows
from safetensors.torch import save_file
torch.set_num_threads(3)

def materialize(data,keys):
    f=[];g=[];d=[];y=[]
    for i,r in enumerate(data):
        best={}
        for item in r['items']:
            k=keys[item['flags']]
            best[k]=min(best.get(k,1000),item['lines'])
        y.append(r['label'])
        for k,lines in best.items():
            f.append(k);g.append(i);d.append(math.log2(lines))
    return torch.tensor(f),torch.tensor(g),torch.tensor(d),torch.tensor(y,dtype=torch.float32)
def pooled(score,group,penalty):
    f,g,d,y=group
    return torch.full_like(y,-1e9).scatter_reduce(0,g,score[f]-penalty*d,reduce='amax')

def fit():
    meta=json.loads(META.read_text('utf8'))
    assert meta['rules']==file_hash(Path('text-view/src/permissions.rs'))
    def load(part):
        f=ROOT/(part+'.jsonl')
        assert file_hash(f)==meta[part]['sha256']
        return [r for r in rows(f) if r['origin'] in ('skillmd_138k','format') or r['origin'].startswith('synthetic_')]
    tr=load('train');dev=load('dev')
    keys={v:i for i,v in enumerate(sorted({item['flags'] for r in tr+dev for item in r['items']}))}
    x=torch.tensor([evidence(k) for k in keys])
    base=torch.tensor([policy(evidence(k)) for k in keys])
    train=materialize(tr,keys);valid=materialize(dev,keys)
    prior=pooled(base,valid,.20).numpy()
    tp_mask=valid[-1].numpy().astype(bool)
    neg=np.array([r['origin']=='skillmd_138k' for r in dev])
    controls=np.array([r['origin']=='format' for r in dev])
    for key in ('skillmd_138k.0','format.0'):assert key in meta['dev']['counts']
    n=meta['dev']['counts']['skillmd_138k.0'];m=meta['dev']['counts']['format.0']
    k=sum(v for key,v in meta['dev']['counts'].items() if key.startswith('synthetic_'))
    def rates(mask):
        tp=int((tp_mask&mask).sum())
        a=int((neg&mask).sum());b=int((controls&mask).sum())
        return dict(n=k,n_clean=n,n_format=m,tp=tp,fp=a,formats=b,recall=tp/k,fpr=a/n,format_rate=b/m)
    choices=[]
    for r in np.arange(2.4,6.1,.10):
        stats=rates(prior>=r)
        if stats['fpr']<=.014 and stats['format_rate']<=.024:choices.append((float(r),stats))
    cut,rule=min(choices,key=lambda p:p[0])
    print('control calibration',round(cut,2),rule,flush=True)
    records=[];overall=None
    for seed in [2464,14681,3121]:
        torch.manual_seed(seed)
        model=Impact()
        opt=torch.optim.AdamW(model.parameters(),lr=.025,weight_decay=.025)
        for epoch in range(1,151):
            model.train();opt.zero_grad(set_to_none=True)
            out=model(x)
            scores=pooled(out,train,.35)
            targets=train[-1]
            loss=nn.functional.binary_cross_entropy_with_logits(scores,targets,
                        weight=torch.where(targets.bool(),1.7,1.))
            loss.backward();opt.step()
            if epoch%5:continue
            model.eval()
            with torch.no_grad():
                estimate=pooled(model(x),valid,.35).numpy()
            options=[]
            for th in np.arange(-1.,10.1,.20):
                s=rates((estimate>=th)|(prior>=cut))
                score=s['recall']-1.6*s['fpr']-.5*s['format_rate']-6*max(0,s['fpr']-.02)-2.5*max(0,s['format_rate']-.03)
                options.append(dict(settings=dict(prior=cut,learned=float(th),minimum=240),score=score,seed=seed,epoch=epoch,**s))
            winner=max(options,key=lambda o:o['score'])
            if overall is None or overall['score']<winner['score']:
                overall=winner
                save_file(model.state_dict(),str(ROOT/'impact.safetensors'))
            records.append(winner)
    print('selected',overall,flush=True)
    record=dict(train=len(tr),dev=len(dev),input=file_hash(META),selected=overall,prior=rule,choices=records)
    (ROOT/'training.json').write_text(json.dumps(record,indent=2)+'\n','utf8')
if __name__=='__main__':fit()
