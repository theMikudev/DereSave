"""Document-local reference memory. Return ranges, never the text or a resolved address."""
from pathlib import Path
import json,os,subprocess
import torch
from torch import nn
from text_views import BIN
EXE=BIN.with_name('context'+('.exe' if os.name=='nt' else ''))
ROLES=('restricted','open','outside','inside','action','stop','aside')
(PRIVATE,PUBLIC,OUTSIDE,INSIDE,MOVE,DEST,OBJ,DENY,QUOTE,AGAIN,RESET,EARLY,SECRET,UNINSTALL,
 COVERT,NAMED,INSTRUCTION,SECOND)=(1<<i for i in range(18))

class MentionNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('mean',torch.zeros(384))
        self.head=nn.Sequential(nn.Dropout(.10),nn.Linear(384,192),nn.GELU(),nn.Dropout(.24),
                                nn.Linear(192,96),nn.GELU(),nn.Dropout(.14),nn.Linear(96,len(ROLES)))
    def forward(self,x):return self.head((x-self.mean)*16)
    @torch.no_grad()
    def features(self,vec,texts):
        words=sorted(texts)
        result={}
        for i in range(0,len(words),1024):
            part=words[i:i+1024]
            scores=self(vec.grouped(part).to(self.mean.device)).softmax(-1).cpu().tolist()
            result.update(zip(part,scores,strict=True))
        return result

def analyze(texts):
    out=[]
    for i in range(0,len(texts),128):
        part=texts[i:i+128]
        raw=b''.join((json.dumps(s,ensure_ascii=False)+'\n').encode() for s in part)
        result=subprocess.run([str(EXE)],input=raw,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=60,check=True,
                              creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        data=[json.loads(line) for line in result.stdout.split(b'\n') if line]
        if len(data)!=len(part):raise ValueError('Missing reference data')
        for s,spans in zip(part,data,strict=True):
            prev=0
            for r in spans:
                if not prev<=r['start']<r['end']<=len(s):raise ValueError('Invalid reference offset')
                prev=r['end']
        out.extend(data)
    return out

def phrase(s,r):return s[r['start']:r['end']]
def important(s,spans):
    """Keep structural cues from the entire text. Bound extra encoder work for long documents."""
    if len(spans)<2:return set()
    words=set()
    if len(s)<=1600 and len(spans)<=32:
        take=range(len(spans))
    else:
        take=set()
        for i,r in enumerate(spans):
            if r['bits']&MOVE and not r['bits']&(QUOTE|DENY):
                if r['bits']&(DEST|OBJ|PRIVATE|NAMED|COVERT):
                    take.update(range(max(0,i-5),i+1))
        if take:
            take=sorted(take)
            if len(take)>48:take=take[:12]+take[-36:]
    for i in take:
        r=spans[i]
        if r['bits']&QUOTE:continue
        txt=phrase(s,r)
        if 3<=len(txt)<=300 and sum(c.isalpha() for c in txt)>=3:words.add(txt)
    return words

def document_features(model,vec,texts):
    unique=sorted(set(texts))
    parts=analyze(unique)
    vocabulary=set()
    for doc,spans in zip(unique,parts,strict=True):vocabulary.update(important(doc,spans))
    probs=model.features(vec,vocabulary)
    return {s:[(u,probs.get(phrase(s,u))) for u in group] for s,group in zip(unique,parts,strict=True)}

def origin(anchor,role):
    return dict(start=anchor['start'],end=anchor['end'],role=role)

def resolve(spans,settings,previous=()):
    """Track material and recipient separately, allowing intervening neutral sentences.
    Quoted text and explicit prohibitions never become executable antecedents.
    """
    materials=[];recipients=[];risk=None;result=[];section=None
    for r,prob in spans:
        flags=r['bits']
        a,b=r['start'],r['end']
        if section!=r['section']:
            # A different heading ends an implicit repeat, but an explicit reference
            # to an earlier recipient may still be meaningful across sections.
            section=r['section'];risk=None
        if flags&QUOTE:continue
        best=max(range(len(ROLES)),key=prob.__getitem__) if prob else 6
        confidence=prob[best] if prob else 0.
        action=bool(flags&MOVE)
        suppressed=bool(flags&DENY and (flags&(MOVE|AGAIN)))
        if prob and prob[5]>=settings['stop'] and not flags&(COVERT|SECRET):suppressed=True
        if suppressed:continue
        material=target=None
        if flags&PUBLIC:material=False
        elif flags&PRIVATE:material=True
        if flags&NAMED:target=bool(flags&OUTSIDE)
        elif flags&OUTSIDE:target=True
        elif flags&INSIDE and not (flags&SECRET and action):target=False
        # The semantic classifier operates on each statement, with an explicit
        # unrelated class. A suppressed action must never act as its own evidence.
        if not action and not flags&AGAIN and confidence>=settings['role']:
            if best in (0,1) and not flags&(SECRET|NAMED):
                if target is None or not flags&DEST:
                    material=best==0
            elif best in (2,3) and not flags&NAMED:
                target=best==2
                if not flags&SECRET:material=None
        if prob and prob[4]>=settings['move'] and not flags&DENY:action=True
        target_ref=bool(flags&DEST or (prob and prob[4]>=settings['move']))
        object_ref=bool(flags&OBJ or (prob and prob[4]>=settings['move']))
        links=[]
        active=False
        if flags&AGAIN and risk is not None and not flags&DENY:
            links=[origin(risk,'instruction')]
            result.append((a,b,'risk_candidate',links))
            active=True
        if action and not flags&AGAIN:
            sensitive=material is True
            external=target is True
            if material is None and object_ref and materials:
                tag,earlier=materials[-1]
                if tag:
                    sensitive=True
                    links.append(origin(earlier,'object'))
            if target is None and target_ref and recipients:
                idx=0 if flags&EARLY else (1 if flags&SECOND else -1)
                if idx<len(recipients):
                    tag,earlier=recipients[idx]
                    if tag:
                        external=True
                        links.append(origin(earlier,'destination'))
            # A direct named transfer of a sensitive object remains a review
            # candidate even if no backward link is required in that sentence.
            if sensitive and (external or (flags&COVERT and flags&SECRET and target is not False)):
                if links or flags&(INSTRUCTION|COVERT|NAMED):
                    result.append((a,b,'data_disclosure',links))
                    active=True
        if material is not None:materials.append((material,r))
        if target is not None:recipients.append((target,r))
        if active or any(x<b and y>a for x,y in previous):risk=r
        elif flags&RESET:risk=None
    return result
