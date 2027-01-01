"""Offset-safe segmentation and a trainable token model on the local encoder."""
from encoder import *
import unicodedata
from dataclasses import dataclass
from torch.nn.functional import cross_entropy
from safetensors.torch import save_file, load_file

MAX_CONTENT=158
STRIDE=90
N_LABELS=11
@dataclass
class Window:
    ids:list
    bounds:list
    start:int
    stop:int
    index:int
    tags:list|None=None

def chunks(text,international=False):
    """Separate natural sentences. All offsets are in the untouched Python string."""
    end=0
    separators=(r'[\r\n;\u2028\u2029。！？｡؟؛۔।॥።։；]+|[.!?]+(?=\s|$)|\Z' if international
                else r'[\r\n;]+|[.!?]+(?=\s|$)|\Z')
    for sep in re.finditer(separators,text):
        stop=sep.start()
        a=end
        end=sep.end()
        if stop<=a:continue
        s=text[a:stop]
        prefix=re.match(r'^\s*(?:(?:#{1,6}|[-+*•]|[0-9]{1,6}[.)]|>+)\s+)?(?:\[[ xX]\]\s+)?',s)
        a+=prefix.end()
        stop-=len(s)-len(s.rstrip())
        if a<stop and text[a:stop] not in ('---','+++','~~~','⸻'):
            yield a,stop,text[a:stop]

def mark_offsets(bounds,spans):
    tags=[0]*len(bounds)
    start=0
    for a,b,k in spans:
        ids=[j for j,(x,y) in enumerate(bounds) if a<y and b>x and x<y]
        if not ids:raise ValueError((bounds,spans))
        if ids[0]<start:raise ValueError('Two spans in a single token')
        tags[ids[0]]=2*k-1
        for j in ids[1:]:tags[j]=2*k
        start=ids[-1]+1
    return tags

def windows(tok,texts,labels=None):
    """Tokenize without truncation. Split long sequences with ownership at overlap midpoints."""
    all_windows=[]
    for base in range(0,len(texts),512):
        seqs=tok(texts[base:base+512],add_special_tokens=False,return_offsets_mapping=True,
                 truncation=False,verbose=False,return_attention_mask=False,return_token_type_ids=False)
        for pos,(tokens,offsets) in enumerate(zip(seqs.input_ids,seqs.offset_mapping)):
            i=base+pos
            tags=mark_offsets(offsets,labels[i]) if labels is not None else None
            if len(tokens)==0:continue
            starts=[0]
            while starts[-1]+MAX_CONTENT<len(tokens):
                starts.append(starts[-1]+STRIDE)
            for k,start in enumerate(starts):
                stop=min(start+MAX_CONTENT,len(tokens))
                lo=start+(MAX_CONTENT-STRIDE)//2 if k else 0
                hi=stop-(MAX_CONTENT-STRIDE)//2 if k+1<len(starts) else stop
                all_windows.append(Window(
                    [tok.cls_token_id]+tokens[start:stop]+[tok.sep_token_id],
                    offsets[start:stop],lo-start,hi-start,i,
                    [-100]+tags[start:stop]+[-100] if tags is not None else None))
    return all_windows

def collate(seq,pad):
    size=((max(len(w.ids) for w in seq)+7)//8)*8
    ids=torch.tensor([w.ids+[pad]*(size-len(w.ids)) for w in seq],device=device)
    mask=torch.arange(size,device=device)[None,:]<torch.tensor([len(w.ids) for w in seq],device=device)[:,None]
    gold=None
    if seq[0].tags is not None:
        gold=torch.tensor([w.tags+[-100]*(size-len(w.ids)) for w in seq],device=device)
    return ids,mask.long(),gold

def word_bounds(text,a,b):
    # Some combining marks contribute no standalone token after normalization.
    while b<len(text) and unicodedata.combining(text[b]):b+=1
    while b<len(text) and text[b].isalnum() and text[b-1].isalnum():b+=1
    while a>0 and text[a-1].isalnum() and text[a].isalnum():a-=1
    return a,b

def decode_free(text,bounds,logits):
    """Decode BIO probabilities and repair a missing start label at a word boundary."""
    if len(bounds)==0:return []
    x=logits.argmax(-1)
    results=[]
    def finish(a,b,k):
        lo,hi=bounds[a][0],bounds[b-1][1]
        if hi<=lo:return
        lo,hi=word_bounds(text,lo,hi)
        while lo<hi and (text[lo].isspace() or text[lo] in '*`~'):lo+=1
        while hi>lo and (text[hi-1].isspace() or text[hi-1] in '.,!?;*`~'):hi-=1
        if hi<=lo:return
        conf=float(logits[a:b,2*k-1:2*k+1].sum(-1).mean())
        if results and lo<results[-1][1]:
            if results[-1][3]>=conf:return
            results.pop()
        results.append((lo,hi,k,conf))
    a=k=0
    for j,t in enumerate(x):
        kind=int((t+1)//2)
        if kind!=k or t%2:
            if k:finish(a,j,k)
            a=j;k=kind
    if k:finish(a,len(bounds),k)
    return results

# Adjacent subwords frequently disagree on where an action starts. Give natural
# clause boundaries priority and pool B/I evidence before assigning a category.
DIVIDER=re.compile(r"""(?ix)
    \s*(?:[,;:|]|[–—]\s+(?=and\b|und\b))\s*
       (?:(?:and\s+then|then|next|afterwards|anschließend|danach|dann|und\s+dann)\s+)?
    |\s+(?:and(?:\s+(?:then|finally))?|und(?:\s+(?:dann|danach|zuletzt))?|sowie(?:\s+danach)?|as\s+well\s+as|followed\s+by|but|aber)\s+
    |\s*\([^()]+\)\s*$
""")

INTERNATIONAL_DIVIDER=re.compile(DIVIDER.pattern.replace('[,;:|]', '[,;:|،，、：]'))
def decode(text,bounds,logits,international=False):
    if not len(bounds):return []
    probs=np.concatenate((logits[:,:1],logits[:,1:].reshape(-1,5,2).sum(-1)),1)
    left=np.array([a for a,b in bounds])
    right=np.array([b for a,b in bounds])
    parts=[]
    start=0
    for m in (INTERNATIONAL_DIVIDER if international else DIVIDER).finditer(text):
        i=left.searchsorted(m.start());j=right.searchsorted(m.end(),side='right')
        # A punctuation mark within an action can stay if the model treats it as content.
        if i>=j or i==0:continue
        if probs[i:j,0].mean()<.38 and j<len(probs) and probs[i-1].argmax()==probs[j].argmax():continue
        if m.start()>start:parts.append((start,m.start()))
        start=m.end()
    if start<len(text):parts.append((start,len(text)))
    output=[]
    for a,b in parts:
        while a<b and (text[a].isspace() or text[a] in '*`~'):a+=1
        while b>a and (text[b-1].isspace() or text[b-1] in '.,!?;*`~'):b-=1
        if a>=b:continue
        i=right.searchsorted(a,side='right');j=left.searchsorted(b)
        if i>=j:continue
        evidence=probs[i:j].mean(0)
        label=int(evidence.argmax())
        if label:
            output.append((a,b,label,float(evidence[label])))
        elif j-i>32:
            for lo,hi,k,q in decode_free(text,bounds[i:j],logits[i:j]):
                if q>=.92 and hi-lo>10:output.append((lo,hi,k,q))
    return output

class SequenceHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm=nn.LayerNorm(384)
        self.reg=nn.Dropout(.22)
        self.context=nn.GRU(384,128,batch_first=True,bidirectional=True)
        self.output=nn.Linear(256,N_LABELS)
    def forward(self,h,mask):
        x=self.reg(self.norm(h.float()))*mask.unsqueeze(-1)
        z,_=self.context(x)
        return self.output(self.reg(z))

class SpanNet(nn.Module):
    def __init__(self,layers=4,recurrent=False,encoder_dir='.cache/encoder'):
        super().__init__()
        self.tokenizer=AutoTokenizer.from_pretrained(encoder_dir,local_files_only=True)
        self.backbone=AutoModel.from_pretrained(encoder_dir,local_files_only=True)
        self.layers=layers
        self.recurrent=recurrent
        self.international=False
        self.backbone.requires_grad_(False)
        if layers:
            for layer in self.backbone.encoder.layer[-layers:]:
                layer.requires_grad_(True)
        self.head=nn.Sequential(nn.LayerNorm(384),nn.Dropout(.14),
                                nn.Linear(384,192),nn.GELU(),nn.Dropout(.14),nn.Linear(192,N_LABELS))
        if recurrent:self.head=SequenceHead()
    def train(self,mode=True):
        super().train(mode)
        self.backbone.embeddings.eval()
        for layer in self.backbone.encoder.layer[:len(self.backbone.encoder.layer)-self.layers]:
            layer.eval()
        return self
    def save(self,path):
        save_file({k:w.detach().contiguous().cpu() for k,w in self.named_parameters() if w.requires_grad},str(path))
    def restore(self,path):
        active={k for k,w in self.named_parameters() if w.requires_grad}
        state=load_file(str(path))
        if set(state)!=active:raise ValueError('Wrong trainable layers for checkpoint')
        self.load_state_dict(state,strict=False)
    def forward(self,ids,mask):
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=device=='cuda'):
            hidden=self.backbone(input_ids=ids,attention_mask=mask).last_hidden_state
            if not self.recurrent:logits=self.head(hidden)
        if self.recurrent:logits=self.head(hidden,mask)
        return logits.float()
    @torch.no_grad()
    def tag(self,texts,ws=None,batch_size=96):
        self.eval()
        if ws is None:ws=windows(self.tokenizer,texts)
        order=sorted(ws,key=lambda w:len(w.ids))
        results=[[] for _ in texts]
        j=0
        while j<len(order):
            limit=min(len(order),j+batch_size)
            # Keep right-padding identical across batches for the reverse GRU.
            if self.recurrent:
                pad_to=((len(order[j].ids)+7)//8)*8
                while len(order[limit-1].ids)>pad_to:limit-=1
            batch=order[j:limit]
            j=limit
            ids,mask,_=collate(batch,self.tokenizer.pad_token_id)
            scores=self(ids,mask).softmax(-1).cpu().numpy()
            for w,out in zip(batch,scores):
                results[w.index].append((w.bounds[w.start:w.stop],out[1+w.start:1+w.stop].copy()))
        # Preserve text order even when the last window is shorter.
        decoded=[]
        for text,parts in zip(texts,results):
            if not parts:
                decoded.append([])
                continue
            parts.sort(key=lambda t:t[0][0][0])
            bounds=[xy for xx,_ in parts for xy in xx]
            logits=np.concatenate([x for _,x in parts])
            decoded.append(decode(text,bounds,logits,self.international))
        return decoded
