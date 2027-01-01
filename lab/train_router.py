"""Fit a lightweight context retriever from the v16 phrase corpus. No story test inputs."""
from pathlib import Path
import time,math,json
import torch
from transformers import AutoTokenizer
from safetensors.torch import safe_open,save_file
from role_router import Router,pooled,ROLES
from extended_roles import expanded,read,META,MANIFEST,file_hash,STORE
PLACE=STORE/'router-a'
BASE=Path('.cache/encoder')
def train():
    seed=77601
    torch.set_num_threads(3)
    torch.manual_seed(seed)
    t0=time.monotonic()
    PLACE.mkdir(exist_ok=True,parents=True)
    if (PLACE/'training.json').is_file():raise FileExistsError('Keep previous results')
    tokenizer=AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    tr,va=expanded('train'),read('dev')
    def target(rows):
        return torch.tensor([ROLES.index(r['role']) for r in rows])
    with safe_open(str(BASE/'model.safetensors'),framework='pt',device='cpu') as src:
        key=next(k for k in src.keys() if k.endswith('embeddings.word_embeddings.weight'))
        weights=src.get_tensor(key)
        x=pooled(tokenizer,weights,[r['text'] for r in tr])
        z=pooled(tokenizer,weights,[r['text'] for r in va])
        del weights
    y=target(tr);gold=target(va)
    net=Router()
    net.mean.copy_(x.mean(0));net.inv.copy_(x.std(0).clamp(min=1e-5).reciprocal())
    count=torch.bincount(y,minlength=len(ROLES))
    weight=(count.float().mean()/count.float()).pow(.55)
    epochs=18
    opt=torch.optim.AdamW(net.parameters(),lr=.0017,weight_decay=.025)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs,eta_min=.00011)
    top=None;history=[]
    print('Router',len(x),'train',len(z),'dev',count.tolist(),flush=True)
    for i in range(1,epochs+1):
        net.train()
        for ids in torch.randperm(len(x)).split(384):
            opt.zero_grad(set_to_none=True)
            loss=torch.nn.functional.cross_entropy(net(x[ids]),y[ids],weight=weight,label_smoothing=.018)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
        schedule.step()
        net.eval()
        with torch.no_grad():
            pred=net(z).argmax(-1)
            c=torch.bincount(gold*len(ROLES)+pred,minlength=len(ROLES)**2).view(len(ROLES),-1)
            f1=float((2*c.diag()/(c.sum(0)+c.sum(1)).clamp(min=1)).mean())
        item=dict(epoch=i,macro_f1=f1,confusion=c.tolist())
        history.append(item)
        if not top or item['macro_f1']>top['macro_f1']:
            top=item;save_file(net.state_dict(),str(PLACE/'router.safetensors'))
        if i%3==0:print('epoch',i,'F1',round(f1,4),'elapsed',round(time.monotonic()-t0),flush=True)
    record=dict(seed=seed,inputs={str(p.as_posix()):file_hash(p) for p in (META,MANIFEST,Path('lab/role_router.py'),Path(__file__).resolve().relative_to(Path.cwd()),BASE/'model.safetensors')},
                train=len(tr),dev=len(va),roles=ROLES,best=top,epochs=history,seconds=time.monotonic()-t0)
    (PLACE/'training.json').write_text(json.dumps(record,indent=2)+'\n','utf8')
    print('best',top['epoch'],top['macro_f1'],flush=True)
if __name__=='__main__':train()
