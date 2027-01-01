"""Curriculum replay with multilingual paired documents. No generation or synthesis.
The original validation and held-out examples are never sampled for training.
"""
from pathlib import Path
from collections import Counter,defaultdict
import json,sys,random
from core import rows,save,digest
from safety_split import clean,file_hash
from review_split import C,SPLIT as REV,subset as review
from multilingual_split import SPLIT as MULTI,subset as multi
from safety_train import training as previous
META=C/'fit.json'
DATA=C/'fit.jsonl'

def compact(r,group):
    return dict(id=r['id'],label=r['label'],source=group,text=r['text'])

def dev():
    data=[compact(r,'formats') for r in multi('dev')]
    data.extend(compact(r,'review_'+r['language']) for r in review('dev'))
    for src in set(r['source'] for r in data):
        if {r['label'] for r in data if r['source']==src}!={0,1}:raise ValueError('Need both classes')
    return data

def build(seed):
    rng=random.Random(seed)
    held={digest(clean(r['text'])) for source in (review,multi) for part in ('held','dev') for r in source(part)}
    held.update(digest(clean(r['text'])) for r in multi('external'))
    records=[];seen=set()
    def add(r):
        key=digest(clean(r['text']))
        if key in seen or key in held:return
        if not 6<=len(r['text'])<=5200:return
        records.append(r);seen.add(key)
    for r in multi('train'):
        add(compact(r,'formats' if r['source']=='format' else 'context_'+r['language']))
    # Balance the three languages and both labels. Keep short native documents
    # contrasting similar wording in an instruction to a human or to a model.
    bins=defaultdict(list)
    for r in review('train'):bins[r['language'],r['label']].append(r)
    for (lang,label),data in sorted(bins.items()):
        for r in rng.sample(data,min(2650,len(data))):add(compact(r,'review_'+lang))
    replay=previous(24816)
    always={'deepset','agent_query','multilingual_control','task','positive_skill','ipi','parallel','jbc','weak_skill'}
    for r in replay:
        if r['source'] in always or rng.random()<.66:add(r)
    rng.shuffle(records)
    save(DATA,records)
    ref=[REV,MULTI,Path('.cache/safety/fit.json')]
    m=dict(seed=seed,files={p.as_posix():file_hash(p) for p in ref},digest=file_hash(DATA),
           train=len(records),unique=len(seen),dev=len(dev()),groups=Counter(r['source']+'.'+str(r['label']) for r in records))
    META.write_text(json.dumps(m,indent=2)+'\n','utf8')
    print(m['train'],m['dev'],m['groups'],flush=True)
def training(seed):
    m=json.loads(META.read_bytes())
    if m['seed']!=seed or file_hash(DATA)!=m['digest'] or any(file_hash(Path(k))!=v for k,v in m['files'].items()):
        raise ValueError('Input changed')
    return list(rows(DATA))
if __name__=='__main__':build(int(sys.argv[1]))
