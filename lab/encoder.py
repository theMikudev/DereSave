from core import *
import os,time
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ['TOKENIZERS_PARALLELISM']='false'
import torch,numpy as np
from torch import nn
from torch.nn.functional import normalize
from transformers import AutoModel,AutoTokenizer
device='cuda' if torch.cuda.is_available() else 'cpu'
torch.set_num_threads(int(os.environ.get('YANDERE_THREADS','3')))
class Vectorizer:
    def __init__(self,folder='.cache/encoder'):
        self.tokenizer=AutoTokenizer.from_pretrained(folder,local_files_only=True)
        self.model=AutoModel.from_pretrained(folder,local_files_only=True).eval().to(device)
    @torch.no_grad()
    def embed(self,texts):
        out=torch.empty((len(texts),384))
        order=sorted(range(len(texts)),key=lambda i:len(texts[i]))
        for j in range(0,len(order),96):
            ids=order[j:j+96]
            tok=self.tokenizer([texts[i] for i in ids],padding=True,truncation=True,max_length=512,return_tensors='pt').to(device)
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=device=='cuda'):
                h=self.model(**tok).last_hidden_state
            mask=tok.attention_mask.float().unsqueeze(2)
            out[ids]=normalize((h.float()*mask).sum(1)/mask.sum(1),dim=1).cpu()
        return out
    @torch.no_grad()
    def grouped(self,texts):
        """Trim padding by grouping similar token lengths for CPU inference."""
        if device!='cpu':return self.embed(texts)
        output=torch.empty((len(texts),384))
        if not texts:return output
        raw=self.tokenizer(texts,truncation=True,max_length=512,return_attention_mask=False,
                           return_token_type_ids=False,verbose=False)
        bins={}
        for i,tokens in enumerate(raw.input_ids):
            bins.setdefault((len(tokens)+7)//8,[]).append(i)
        for size,indices in bins.items():
            batch=min(96,max(1,4096//(8*size)))
            for j in range(0,len(indices),batch):
                ids=indices[j:j+batch]
                width=max(len(raw.input_ids[i]) for i in ids)
                rows=[raw.input_ids[i] for i in ids]
                x=torch.tensor([v+[self.tokenizer.pad_token_id]*(width-len(v)) for v in rows])
                mask=(torch.arange(width)[None,:]<torch.tensor([len(v) for v in rows])[:,None]).long()
                h=self.model(input_ids=x,attention_mask=mask).last_hidden_state
                weights=mask.float().unsqueeze(2)
                output[ids]=normalize((h.float()*weights).sum(1)/weights.sum(1))
        return output

def classifier():
    if VERSION not in ('0.1.0-alpha.1','0.1.0-alpha.2'):
        raise ValueError('This script only supports historical classifiers. Use the contextual pipeline.')
    return nn.Sequential(nn.Linear(385 if V2 else 1153,192),nn.GELU(),nn.Dropout(.23),nn.Linear(192,64),nn.GELU(),nn.Linear(64,len(LABELS)))
def features(x,y):
    similarity=(x*y).sum(1,keepdim=True)
    if V2:
        # Share the relation across domains instead of memorizing individual purposes.
        return torch.cat([x,torch.where(y.norm(dim=1,keepdim=True)>0,similarity-0.32,0.6)],1)
    return torch.cat([x,y,torch.abs(x-y),similarity],1)
def vectors(texts,tag):
    key=digest(json.dumps(texts))[:16]
    file=Path('.cache')/(tag+key+'.npy')
    if not file.exists():
        a=Vectorizer().embed(texts)
        np.save(file,a.numpy())
    return torch.from_numpy(np.load(file))

