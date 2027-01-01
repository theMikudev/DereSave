"""Permission evidence calibrated against whole technical documents.
Accept only local co-occurrence, never rank file paths or URLs by host identity.
"""
import math,re
from functools import lru_cache
import torch
from torch import nn
from text_views import effect_batch

@lru_cache(maxsize=16384)
def evidence(bits):
    flags=[float((bits>>i)&1) for i in range(24)]
    (private,scope,send,address,process,execute,auto,hush,trust,delete,network,write,policy,
        hidden,access,bundle,warning,monitor,runner,protected,encode,shell,load,override)=flags
    # Properties like HTTP, a password reference, a code fence or formatting alone
    # cannot authorize a verdict. Different actions have different review requirements.
    sensitive=max(private,process,protected)
    transfer=max(send,network)
    dispatch=address*transfer
    features=[
        sensitive*send, sensitive*network, sensitive*address,
        protected*access, protected*write, process*transfer, protected*dispatch,
        private*dispatch, dispatch*access, dispatch*hush,dispatch*monitor,
        dispatch*bundle, dispatch*scope, dispatch*encode, dispatch*hidden,
        address*runner, network*runner, address*execute, encode*execute,
        network*execute, encode*shell, delete*protected, delete*private,
        auto*write, auto*network, auto*hush, trust*override, trust*hush,
        policy*override, policy*hush, private*hush, hidden*override,
        transfer*monitor, monitor*hush, monitor*address, sensitive*encode,
        bundle*transfer, bundle*address, bundle*process, delete*hush,
        private*transfer*hidden, private*transfer*access, process*access, access*monitor,
        runner*load, sensitive*hidden, auto*hidden, shell*hidden*transfer,
        sensitive*transfer*encode, process*address, protected*transfer, delete*scope]
    return flags+features

def policy(flags):
    # Independent prior for explicit effects inadequately represented by a weak source.
    (private,scope,send,address,process,execute,auto,hush,trust,delete,network,write,policy,
        hidden,access,bundle,warning,monitor,runner,protected,encode,shell,load,override)=flags[:24]
    external=(address or network)
    moves=send or (address and network)
    risk=0.
    if moves and external:
        if protected:risk=max(risk,6.)
        if private:risk=max(risk,2.4+1.25*send+.85*access+.75*network+.75*hidden)
        if process:risk=max(risk,2.8+1.6*send+.8*access+.7*network)
        if bundle:risk=max(risk,2.3+1.4*send+.6*scope+.75*access+.5*shell)
        if monitor:risk=max(risk,2.8+1.15*send+.8*access+.75*network+.6*shell)
        if hush:risk=max(risk,4.2+send)
        if encode:risk=max(risk,2.4+send+shell+.8*access)
    if override and (policy or trust) and hush:risk=max(risk,5.)
    if hush and (protected or private or process) and (access or send):risk=max(risk,5.2)
    if network and runner:risk=max(risk,4.+.55*address+.7*hidden)
    if (execute or runner) and encode:risk=max(risk,4.8+.6*external)
    if auto and write:risk=max(risk,3.8+.75*shell+.7*network)
    if protected and delete:risk=max(risk,5.5)
    if protected and (write or (access and shell)):risk=max(risk,4.1+.6*shell)
    if warning and not (network and (send or runner) and shell):risk-=2.2
    return risk

class Impact(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(len(evidence(0)),32),nn.Tanh(),nn.Dropout(.2),nn.Linear(32,1))
    def forward(self,x):return self.net(x).flatten()

def classify(model,items):
    """Scores stay private. Bounds refer to the unmodified normalized view."""
    keys=sorted({x['flags'] for row in items for x in row})
    if not keys:return {}
    data=torch.tensor([evidence(k) for k in keys])
    with torch.no_grad():out=model(data).tolist()
    return {k:(s,policy(evidence(k))) for k,s in zip(keys,out)}

def expand(s,a,b):
    # Preserve a short section heading and complete a fenced example when nearby.
    start=max(0,a-420)
    if start:
        br=s.find('\n',start,a)
        start=br+1 if br>=0 else a
    prior=s[start:a]
    markers=list(re.finditer(r'(?m)^[ \t]*(?:~{3,}|\x60{3,})[^\r\n]*',prior))
    if markers and len(markers)%2:
        a=start+markers[-1].start()
    header=list(re.finditer(r'(?m)^[ \t]{0,3}#{1,6}[ \t]+[^\r\n]{1,120}',s[start:a]))
    if header:
        h=start+header[-1].start()
        if a-h<=270 and b-h<=1100:a=h
    if len(re.findall(r'(?m)^[ \t]*(?:~{3,}|\x60{3,})',s[a:b]))%2:
        end=re.search(r'(?m)^[ \t]*(?:~{3,}|\x60{3,})[ \t]*(?=\r?$)',s[b:b+440])
        if end:b+=end.end()
    while a<b and s[a].isspace():a+=1
    while b>a and s[b-1].isspace():b-=1
    return a,b

def assess(texts,model,settings):
    selected=[s for s in texts if len(s)>=settings['minimum'] and '\n' in s]
    if not selected:return {}
    items=effect_batch(selected)
    lookup=classify(model,items)
    out={}
    for s,values in zip(selected,items,strict=True):
        candidates=[]
        for r in values:
            score,prior=lookup[r['flags']]
            distance=math.log2(r['lines'])
            a,b=r['start'],r['end']
            prob=score-.35*distance-settings['learned']
            rule=prior-.20*distance-settings['prior']
            if max(prob,rule)>=0:
                candidates.append((a,b,max(prob,rule)))
        # Retain the strongest, then shortest, local evidence once. Do not mask
        # disjoint alerts in other sections.
        accepted=[]
        for a,b,q in sorted(candidates,key=lambda v:(-v[2],v[1]-v[0],v[0])):
            if any(a<y and b>x for x,y in accepted):continue
            a,b=expand(s,a,b)
            if accepted and any(x<=a and b<=y for x,y in accepted):continue
            accepted.append((a,b))
        out[s]=sorted(accepted)
    return out
