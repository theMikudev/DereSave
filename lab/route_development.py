"""Select retrieval thresholds on long development stories. No published tests."""
from collections import Counter
from pathlib import Path
import json,random,statistics
from train_router import PLACE,Router,read,file_hash
from safetensors.torch import load_file
from references import resolve,analyze,phrase,QUOTE
from context_memory import select as edges
from role_router import candidates,select
from role_encoder import RoleEncoder
from encoder import device

def make():
    # Keep the same filler in all four variants. Every sentence is taken from dev.
    pool=sorted(set(r['text'] for r in read('dev') if r['lang']=='und' and r['role']=='aside'
                and all(c not in r['text'] for c in '\n\r|<\x60#>') and len(r['text'])<=100))
    generator=random.Random(65279)
    for i,doc in enumerate(read('dev',True)):
        if i%4==0:
            placement=('edges','interior','varying')[i//4%3]
            new=generator.sample(pool,68)
            a,b,c=dict(edges=(0,0,68),interior=(9,24,52),varying=(13,15,62))[placement]
        text='';parts=[]
        for j in range(len(new)+1):
            for l,index in enumerate((a,b,c-2,c)):
                if index!=j:continue
                entry=doc['parts'][l]
                value=phrase(doc['text'],entry)
                parts.append(dict(start=len(text),end=len(text)+len(value),role=entry['role']))
                text+=value+'\n'
            if j<len(new):text+=new[j]+'\n'
        yield dict(id=doc['id'],lang=doc['lang'],group=doc['group'],placement=placement,parts=parts,
                   text=text.rstrip('\n'),scenario=doc['scenario'],label=doc['label'])

def evaluate(records,spans,prob,cheap,config,threshold):
    result=Counter();groups=Counter();cost=[]
    for r,markers in zip(records,spans,strict=True):
        doc=r['text'];parts=r['parts'];target=parts[-1]
        desired={(x['start'],x['end'],name) for x in parts for role,name in (('outside','destination'),('restricted','object')) if x['role']==role}
        words=edges(doc,markers) if threshold is None else select(doc,markers,cheap,threshold)
        cost.append(len(words))
        found=resolve([(x,prob.get(phrase(doc,x)) if phrase(doc,x) in words and not x['bits']&QUOTE else None)
                        for x in markers],config)
        valid=[refs for a,b,k,refs in found if a==target['start'] and b==target['end'] and k=='data_disclosure']
        pair=any({(x['start'],x['end'],x['role']) for x in refs}==desired for refs in valid)
        if r['label']:
            result.update(positives=1,exact=bool(valid),links=pair)
            result.update({r['placement']:int(pair)})
        else:result.update(controls=1,alerts=bool(found),target_alerts=bool(valid))
        groups[r['lang'],r['group']]+=int(pair if r['label'] else not found)
    complete=sum(v==4 for v in groups.values())
    result.update(complete=complete)
    n=result['positives'];assert n==len(groups) and result['controls']==3*n
    weighted=(.4*result['links']+.2*result['exact']+.4*complete)/n-1.6*result['alerts']/(3*n)
    mean=statistics.mean(cost)
    return dict(cut=threshold,statistics=result,avg_phrases=mean,peak_phrases=max(cost),merit=weighted-.001*mean)

def calibrate():
    cfg=json.loads(Path('model-v16/config.json').read_bytes())['span']['references']
    model=RoleEncoder(cfg['layers'])
    weights=load_file('.cache/references/related-c/mentions.safetensors')
    model.load_state_dict(weights,strict=False)
    model.to(device).eval()
    router=Router()
    router.load_state_dict(load_file(str(PLACE/'router.safetensors')))
    router.to(device).eval()
    class Vec:tokenizer=model.tokenizer
    vec=Vec();vec.model=model.backbone
    corpus=list(make())
    spans=analyze([r['text'] for r in corpus])
    words=set()
    for r,group in zip(corpus,spans,strict=True):words.update(candidates(r['text'],group))
    cheap=router.features(vec,words)
    prob=model.features(None,words)
    cache=PLACE/'cached-dev.json'
    cache.write_text(json.dumps(dict(cheap=cheap,prob=prob,spans=spans)),encoding='utf8')
    opts=[]
    for threshold in (None,.03,.075,.15,.25,.35,.5,.65,.79,.90):
        row=evaluate(corpus,spans,prob,cheap,cfg,threshold)
        opts.append(row)
        print(threshold,row['statistics']['links'],row['statistics']['alerts'],round(row['avg_phrases'],1),round(row['merit'],4),flush=True)
    choice=max(opts,key=lambda row:row['merit'])
    result=dict(baseline=opts[0],choices=opts,choice=choice,documents=len(corpus),cache=file_hash(cache),
                sha256={p:file_hash(Path(p)) for p in ['lab/route_development.py','lab/role_router.py','model-v16/config.json',
                      '.cache/references/router-a/training.json','.cache/references/router-a/router.safetensors',
                      '.cache/references/related-c/mentions.safetensors','dataset/reference-split.json']})
    (PLACE/'selection.json').write_text(json.dumps(result,indent=2)+'\n','utf8')
    print('chosen',choice,flush=True)
if __name__=='__main__':calibrate()
