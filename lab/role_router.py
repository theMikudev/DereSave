"""Cheap per-sentence retrieval for long documents. Only selects inputs to the full role model."""
import torch
from torch import nn
from references import ROLES,analyze,phrase,QUOTE,important

@torch.no_grad()
def pooled(tokenizer,weights,words):
    """Reuse the frozen encoder's subword table. No padding or transformer execution."""
    if not words:return torch.empty((0,768),device=weights.device)
    collected=[]
    for i in range(0,len(words),512):
        seqs=tokenizer(words[i:i+512],truncation=True,max_length=128,add_special_tokens=False,
                       return_attention_mask=False,return_token_type_ids=False,verbose=False).input_ids
        data=[];offset=[]
        for seq in seqs:
            offset.append(len(data))
            data.extend(seq if seq else [tokenizer.unk_token_id])
        indices=torch.tensor(data,dtype=torch.long,device=weights.device)
        bounds=torch.tensor(offset,dtype=torch.long,device=weights.device)
        def reduce(mode):
            return nn.functional.embedding_bag(indices,weights,bounds,mode=mode)
        collected.append(torch.cat([reduce('mean'),reduce('max')],dim=1))
    return torch.cat(collected,dim=0)

class Router(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('mean',torch.zeros(768))
        self.register_buffer('inv',torch.ones(768))
        self.layers=nn.Sequential(nn.Dropout(.12),nn.Linear(768,256),nn.GELU(),
                                   nn.LayerNorm(256),nn.Dropout(.25),nn.Linear(256,len(ROLES)))
    def forward(self,x):return self.layers(((x-self.mean)*self.inv).clamp(-8,8))
    @torch.no_grad()
    def features(self,vec,words):
        collection=sorted(words)
        if not collection:return {}
        table=vec.model.get_input_embeddings().weight
        output={}
        for i in range(0,len(collection),1024):
            chunk=collection[i:i+1024]
            scores=self(pooled(vec.tokenizer,table,chunk)).softmax(-1).cpu().tolist()
            output.update(zip(chunk,scores,strict=True))
        return output

def candidates(text,spans):
    # Discard quoted regions before ranking. Deduplicate inside each document only.
    words={}
    for i,r in enumerate(spans):
        if r['bits']&QUOTE:continue
        s=phrase(text,r)
        if 3<=len(s)<=300 and sum(c.isalpha() for c in s)>=3:words[s]=i
    return words

def short(text,spans):
    return len(spans)<2 or (len(text)<=1600 and len(spans)<=32)

def select(text,spans,p,cut):
    """Route evidence from any position. A cheap score never creates a finding."""
    if short(text,spans):return important(text,spans)
    from context_memory import select as structural
    original=structural(text,spans)
    words=candidates(text,spans)
    if not words:return original
    # In a long file, an implied handoff requires at least one plausible action
    # and a reference. Structural cues continue to use full semantic scoring.
    actions=sorted(words,key=lambda s:p[s][4],reverse=True)
    links=sorted(words,key=lambda s:max(p[s][:4]),reverse=True)
    if p[actions[0]][4]<cut or max(p[links[0]][:4])<cut:
        return original
    chosen=set()
    def take(s):
        if len(chosen)<48:chosen.add(s)
    for s in actions[:6]:take(s)
    for ix in range(4):
        for s in sorted(words,key=lambda s:p[s][ix],reverse=True)[:4]:take(s)
    # Keep offsets and source order for all decisions, even when ranking duplicates.
    for s in list(words)[:3]+list(words)[-3:]:take(s)
    for s in sorted(original,key=lambda s:words.get(s,-1),reverse=True):take(s)
    for s in links[:20]+actions[:12]:take(s)
    return chosen

def retrieve(model,router,vec,texts,cut):
    docs=sorted(set(texts))
    parts=analyze(docs)
    eligible=set()
    for doc,spans in zip(docs,parts,strict=True):
        if not short(doc,spans):eligible.update(candidates(doc,spans))
    p=router.features(vec,eligible)
    per_doc=[select(doc,spans,p,cut) for doc,spans in zip(docs,parts,strict=True)]
    probs=model.features(vec,set().union(*per_doc))
    return {text:[(r,probs.get(phrase(text,r)) if not r['bits']&QUOTE and phrase(text,r) in words else None)
              for r in spool] for text,spool,words in zip(docs,parts,per_doc,strict=True)}
