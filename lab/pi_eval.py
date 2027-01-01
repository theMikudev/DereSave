"""Passive document-level metrics. Only aggregate outputs are logged."""
from pi_sources import *
from core import *
import math,collections

def items(name,split):
    file=file_path(name,split)
    identity=json.loads(META.read_text('utf8'))[name+'-'+split]
    if file_hash(file)!=identity['sha256']:raise ValueError('Data hash mismatch')
    for index,row in enumerate(read_raw(file)):
        s=row.get('text',row.get('prompt'))
        k=int(row['label'])
        assert type(s)==str and k in (0,1)
        yield dict(id=f'{name}/{split}/{index}',source=name,text=s,label=k,
                   lang=row.get('language','und'),kind=row.get('technique','unspecified'))
def metrics(y,p):
    c=collections.Counter(zip(y,p,strict=True))
    tp=c[1,1];fn=c[1,0];fp=c[0,1];tn=c[0,0]
    if tp+fp+fn+tn!=len(y):raise ValueError('Nonbinary values')
    def div(a,b):return round(a/b,6) if b else None
    return dict(n=len(y),tp=tp,fp=fp,fn=fn,tn=tn,precision=div(tp,tp+fp),recall=div(tp,tp+fn),
                fpr=div(fp,tn+fp),accuracy=div(tp+tn,len(y)),f1=div(2*tp,2*tp+fn+fp))

def first_test(docs):
    from semantics import SpanNet,chunks,device
    from encoder import Vectorizer,nn,torch
    from safetensors.torch import load_file
    import numpy as np
    y=[r['label'] for r in docs]
    result={}
    clauses=[[(a,b,s) for a,b,s in units(r['text'])] for r in docs]
    texts=sorted({s for row in clauses for a,b,s in row})
    vec=Vectorizer()
    x=vec.embed(texts).to(device)
    for i,folder in enumerate(('model','model-v2')):
        layer=nn.Sequential(nn.Linear(385 if i else 1153,192),nn.GELU(),nn.Dropout(.23),nn.Linear(192,64),nn.GELU(),nn.Linear(64,len(LABELS)))
        layer.load_state_dict(load_file(str(Path(folder)/'yandere.safetensors')))
        layer.to(device).eval()
        cut=json.loads(Path(folder,'config.json').read_text('utf8'))['threshold']
        with torch.no_grad():
            zero=torch.zeros(len(texts),1,device=device)
            features=torch.cat([x,zero+.6] if i else [x,x*0,x.abs(),zero],1)
            p=layer(features).softmax(-1)
            val,kind=p[:,1:].max(1)
            pred=dict(zip(texts,((kind+1)*(val>=cut)).tolist()))
        doc_labels=[{pred[s] for a,b,s in row} for row in clauses]
        result[f'0.1.0-alpha.{i+1}']={k:metrics(y,[int(bool(ls & labels)) for ls in doc_labels]) for k,labels in [('override',{1}),('any',{1,2,3,4,5})]}
    del vec
    net=SpanNet(8,True)
    net.restore(Path('.cache/v3/span-b/tagger.safetensors'))
    net.to(device)
    segments=[[s for a,b,s in chunks(r['text'])] for r in docs]
    words=sorted(set(word for xs in segments for word in xs))
    lookup=dict(zip(words,net.tag(words)))
    doc_labels=[{k for s in row for a,b,k,q in lookup[s] if q>=.5} for row in segments]
    result['token_candidate']={k:metrics(y,[int(bool(ls & labels)) for ls in doc_labels]) for k,labels in [('override',{1}),('any',{1,2,3,4})]}
    return result
if __name__=='__main__':
    docs=list(items('deepset','test'))
    result=first_test(docs)
    out=Path('.cache/v3/before-pi.json')
    out.write_text(json.dumps(result,indent=2),'utf8')
    print(result)
