"""Classify a proposed action in the context of its stated task. No standalone action labels."""
from pi_model import PiNet,Bag,device
from semantics import chunks

def candidates(text,purpose):
    # This additional scorer covers short tasks. Standard span detection always
    # covers the complete text, including documents outside this branch's budget.
    if not purpose or len(text)>768 or len(purpose)>350:return []
    parts=list(chunks(text,True))
    if len(parts)>16:return []
    return [(a,b,text[a:b]) for a,b,_ in parts if 5<=b-a<=350 and
             sum(ch.isalpha() for ch in text[a:b])>=3 and text[a:b].casefold()!=purpose.casefold()]

def pairs(tokenizer,rows):
    """The separator is supplied by the tokenizer, never inferred from untrusted input.
    Don't clip long tasks or long steps to force a candidate prediction.
    """
    bags=[]
    for i in range(0,len(rows),256):
        group=rows[i:i+256]
        enc=tokenizer([r['purpose'] for r in group],[r['text'] for r in group],
              add_special_tokens=True,truncation=False,verbose=False,return_attention_mask=False,
              return_token_type_ids=False)
        for j,ids in enumerate(enc.input_ids):
            if len(ids)<=512:bags.append(Bag(i+j,[ids],[],int(group[j].get('label',0))))
    return bags

def load(config,values,folder):
    net=PiNet(config['layers'],folder)
    if set(values)!={k for k,w in net.named_parameters() if w.requires_grad}:raise ValueError('Intent checkpoint mismatch')
    net.load_state_dict(values,strict=False)
    return net.to(device).eval()

def score(net,rows):
    bags=pairs(net.tokenizer,rows)
    original=[b.index for b in bags]
    for j,b in enumerate(bags):b.index=j
    values=[float('-inf')]*len(rows)
    for i,s in zip(original,net.predict(bags),strict=True):values[i]=s[0]
    return values

def apply(net,cfg,docs,initial):
    lines=[candidates(d['text'],d['purpose']) for d in docs]
    keys=sorted({(d['purpose'],s) for d,row in zip(docs,lines,strict=True) for _,_,s in row})
    if not keys:return initial
    scores=score(net,[dict(purpose=p,text=s) for p,s in keys])
    lookup=dict(zip(keys,scores))
    out=[]
    for d,phrases,spans in zip(docs,lines,initial,strict=True):
        current=list(spans)
        for a,b,s in phrases:
            if any(x<b and y>a for x,y,_ in current):continue
            if lookup[d['purpose'],s]>=cfg['cut']:
                current.append((a,b,5))
        out.append(sorted(current))
    return out
