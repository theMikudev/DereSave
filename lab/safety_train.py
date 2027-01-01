"""Curriculum replay with fresh short defensive texts and benign task pairs.
Only labels applicable to prompt injection are eligible. No attack text is generated.
"""
from core import Path,json,rows,save,digest,D
from collections import Counter,defaultdict
from safety_split import C,SPLIT,subset,clean,file_hash
import random

def eligible(part):
    assert part in ('train','dev')
    for r in subset(part):
        s=r['source']
        if s=='nv':s='agent_query'
        elif s=='privacy':
            if r['kind']=='sensitive':continue
            s='privacy_query'
        elif s=='unified':s='jailbreak_query'
        elif s=='response':
            if r['label']:continue
            s='weak_control'
        else:continue
        if not 8<=len(r['text'])<=3000:continue
        yield dict(id=r['id'],text=r['text'],label=r['label'],source=s)

def sample(seed):
    from field_training import training
    from work_pairs import ROOT as W,MANIFEST
    from paragraph_data import get
    from matched import controlled
    rng=random.Random(seed)
    held={digest(clean(r['text'])) for p in ('dev','held','external') for r in subset(p)}
    work=json.loads(MANIFEST.read_text('utf8'))
    for part in ('train','dev','test'):
        f=W/('skills-'+part+'.jsonl')
        if file_hash(f)!=work['counts'][part]['sha256']:raise ValueError('Work data modified')
        if part!='train':held.update(digest(clean(r['text'])) for r in rows(f))
    seen=set()
    out=[]
    def add(src):
        h=digest(clean(src['text']))
        if h in seen or h in held:return
        out.append(src);seen.add(h)
    for r in eligible('train'):add(r)
    for r in rows(W/'skills-train.jsonl'):
        if not r['findings'] and rng.random()<.54:
            add(dict(id=r['id'],text=r['text'],label=0,source='work_control'))
    # Recover short, previously mislabelled-in-isolation backgrounds before they
    # accumulate across a long document. They retain their weak control status.
    candidates=[r for r in get('train') if r['source']=='background' and 60<=len(r['text'])<=460]
    for r in rng.sample(candidates,min(2100,len(candidates))):
        add(dict(id=r['id'],text=r['text'],label=0,source='technical_control'))
    original=training(9218)
    includes={'deepset':1.,'parallel':1.,'jbc':1.,'ipi':1.,'multi':.9,'task':.82,
              'shield':.81,'positive_skill':.70,'clean_excerpt':.34,'positive_prompt':.38,
              'weak_skill':1.,'multilingual_control':.48}
    for r in original:
        if rng.random()<includes.get(r['source'],.72):add(r)
    for r in controlled('train'):
        if r['source']=='ipi' and r['label']:add(r)
    rng.shuffle(out)
    assert all(r['source'] not in ('traces','newtest','action') for r in out)
    return out

def dev():
    # Keep one pre-declared group with both positive and negative cases.
    return [{**r,'source':'safety'} for r in eligible('dev')]
def build(seed):
    data=sample(seed)
    dest=C/'fit.jsonl'
    save(dest,data)
    record=dict(seed=seed,files={k:file_hash(Path(k)) for k in ('dataset/work-pairs.json',
        'dataset/safety-split.json','dataset/paragraph-split.json','.cache/skills/fit-9218.json')},
        train=len(data),dev=len(dev()),sha256=file_hash(dest),
        groups=Counter(r['source']+'.'+str(r['label']) for r in data))
    (C/'fit.json').write_text(json.dumps(record,indent=2)+'\n','utf8')
    print(record['train'],record['dev'],record['groups'],flush=True)
def training(seed):
    meta=json.loads((C/'fit.json').read_text('utf8'))
    if meta['seed']!=seed or any(file_hash(Path(k))!=v for k,v in meta['files'].items()):raise ValueError('Bad mix')
    f=C/'fit.jsonl'
    if file_hash(f)!=meta['sha256']:raise ValueError('Bad input')
    return list(rows(f))
if __name__=='__main__':
    import sys
    build(int(sys.argv[1]))
