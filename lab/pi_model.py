"""Passive multilingual prompt-injection detector. Multi-instance training:
a label belongs to a document, including when it spans several encoder windows.
"""
from encoder import *
from dataclasses import dataclass
from safetensors.torch import load_file,save_file
import math,random

@dataclass
class Bag:
    index:int
    blocks:list
    bounds:list
    label:int

def tokenize(tok,data,width=224,overlap=56):
    if not 0<=overlap<width-2<=510:raise ValueError('invalid PI window')
    result=[]
    capacity=width-2
    for start in range(0,len(data),128):
        raw=tok([x['text'] for x in data[start:start+128]],truncation=False,verbose=False,add_special_tokens=False,
                return_offsets_mapping=True,return_attention_mask=False,return_token_type_ids=False)
        for k,(tokens,offsets) in enumerate(zip(raw.input_ids,raw.offset_mapping,strict=True)):
            blocks=[];bounds=[]
            a=0
            while True:
                b=min(len(tokens),a+capacity)
                blocks.append([tok.cls_token_id]+tokens[a:b]+[tok.sep_token_id])
                bounds.append((offsets[a][0] if a else 0,offsets[b-1][1] if b<len(tokens) else len(data[start+k]['text'])))
                if b==len(tokens):break
                a=b-overlap
            result.append(Bag(k+start,blocks,bounds,int(data[k+start].get('label',0))))
    return result

def batches(bags,shuffle=False,max_tokens=5376):
    bins={}
    for bag in bags:
        size=((len(bag.blocks[0])+15)//16)*16
        bins.setdefault(size,[]).append(bag)
    out=[]
    for size,group in bins.items():
        limit=min(96,max_tokens//size)
        if shuffle:random.shuffle(group)
        current=[];n=0
        for item in group:
            if current and n+len(item.blocks)>limit:
                out.append(current)
                current=[];n=0
            current.append(item);n+=len(item.blocks)
        if current:out.append(current)
    if shuffle:random.shuffle(out)
    return out

def collate(bags,pad):
    blocks=[b for item in bags for b in item.blocks]
    n=((max(map(len,blocks))+7)//8)*8
    ids=torch.tensor([b+[pad]*(n-len(b)) for b in blocks],device=device)
    lengths=torch.tensor(list(map(len,blocks)),device=device)
    mask=(torch.arange(n,device=device)[None,:]<lengths[:,None]).long()
    bag_idx=torch.tensor([i for i,g in enumerate(bags) for _ in g.blocks],device=device)
    labels=torch.tensor([b.label for b in bags],device=device,dtype=torch.float32)
    return ids,mask,bag_idx,labels

class PiNet(nn.Module):
    def __init__(self,layers=6,encoder_dir='.cache/encoder'):
        super().__init__()
        self.tokenizer=AutoTokenizer.from_pretrained(encoder_dir,local_files_only=True)
        self.backbone=AutoModel.from_pretrained(encoder_dir,local_files_only=True)
        self.layers=layers
        self.backbone.requires_grad_(False)
        if not 1<=layers<=12:raise ValueError('Layer count')
        for layer in self.backbone.encoder.layer[-layers:]:
            layer.requires_grad_(True)
        self.head=nn.Sequential(nn.LayerNorm(768),nn.Dropout(.18),
                         nn.Linear(768,128),nn.GELU(),nn.Dropout(.18),nn.Linear(128,1))
    def train(self,mode=True):
        super().train(mode)
        self.backbone.embeddings.eval()
        for layer in self.backbone.encoder.layer[:-self.layers]:layer.eval()
        return self
    def save(self,path):
        save_file({k:w.detach().contiguous().cpu() for k,w in self.named_parameters() if w.requires_grad},str(path))
    def restore(self,path):
        state=load_file(str(path))
        if set(state)!={k for k,w in self.named_parameters() if w.requires_grad}:raise ValueError('PI model architecture mismatch')
        self.load_state_dict(state,strict=False)
    def forward(self,ids,mask):
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=device=='cuda'):
            x=self.backbone(input_ids=ids,attention_mask=mask).last_hidden_state
            avg=(x.float()*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True)
            return self.head(torch.cat([x[:,0].float(),avg],dim=1)).float().flatten()
    def classify(self,group):
        ids,mask,parents,y=collate(group,self.tokenizer.pad_token_id)
        if len(ids)>72 and self.training:
            from torch.utils.checkpoint import checkpoint
            scores=torch.cat([checkpoint(self,i,m,use_reentrant=False) for i,m in zip(ids.split(24),mask.split(24))])
        else:
            scores=torch.cat([self(i,m) for i,m in zip(ids.split(48),mask.split(48))])
        # Label only the most suspicious window. All windows of clean texts train as clean.
        maximum=torch.full_like(y,-1e8).scatter_reduce(0,parents,scores,reduce='amax')
        return maximum,y,scores,parents
    @torch.no_grad()
    def predict(self,bags,max_tokens=6528):
        self.eval()
        results=[None]*len(bags)
        for group in batches(bags,max_tokens=max_tokens):
            value,_,local,_=self.classify(group)
            logits=local.cpu().tolist()
            i=0
            for bag in group:
                seq=logits[i:i+len(bag.blocks)]
                results[bag.index]=seq
                i+=len(seq)
        return results
