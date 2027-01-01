"""Supervised domain adaptation for document classification, with source-balanced replay.
Fresh skill data never inherit a segment or boundary label from the whole document.
"""
import json,random,collections,sys
from pathlib import Path
from field_split import ROOT as SKILLS,subset,normalized,digest,rows,save
from pi_sources import file_hash
from matched import controlled,matched_docs
from core import D

def heldout():
    for source in ('.cache/pi','.cache/extend','.cache/coverage'):
        for split in ('test','dev'):
            yield from rows(Path(source)/(split+'.jsonl'))
    for split in ('validation','test','skillsbench_infile','adversarial_200'):
        yield from subset(split)
    for path in ('dataset/test','dataset/dev','dataset/fresh-96','dataset/tags-dev','dataset/challenge',
            '.cache/pi/formats-dev','.cache/pi/atr','.cache/coverage/skill-test','.cache/field',
            '.cache/matched/skills-dev','.cache/matched/skills-test','.cache/matched/skills-exploratory'):
        yield from rows(path+'.jsonl')

def material(seed):
    from train_pi import data,additional
    rng=random.Random(seed)
    held={digest(normalized(r['text'])) for r in heldout()}
    covered=set()
    def unique(r):
        key=digest(normalized(r['text']))
        if key in held or key in covered:return False
        covered.add(key)
        return True
    items=[]
    def add(text,y,origin,src):
        row=dict(text=text,source=origin,label=y,id=src)
        if unique(row):items.append(row)
    # Positives are unmodified. Keep every available positive window together.
    # A sampled negative span is a weak control. Its objective is to prevent
    # learning that a short document always represents an elevated risk.
    for row in subset('train'):
        s=row['text']
        if not row['label']:
            width=rng.choice([380,620,740,1120,1390,1820,2520])
            if len(s)>width:
                start=rng.choice([0,len(s)-width,rng.randint(0,len(s)-width)])
                s=s[start:start+width]
            kind='clean_excerpt'
        else:
            kind='positive_skill' if row['origin'].startswith('synthetic_') else 'positive_prompt'
        add(s,row['label'],kind,row['id'])
    first=data('train')+additional('train')+controlled('train')
    by_source=collections.defaultdict(list)
    for x in first:by_source[x['source'],x['label']].append(x)
    limits=dict(shield=2100,multi=2600,neural=1800,opg=1750,oasst=650,jbc=800,parallel=2200,ipi=2150,deepset=1000)
    for (source,y),pool in sorted(by_source.items()):
        for r in rng.sample(pool,min(len(pool),limits[source])):
            if len(r['text'])<=10000:add(r['text'],y,source,r['id'])
    for r in matched_docs('train'):
        if not r['findings']:add(r['text'],0,'multilingual_control',r['id'])
    extra=[[],[]]
    for r in rows(D/'train.jsonl'):
        labels={f['label'] for f in r['findings']}
        extra[int('instruction_override' in labels)].append(r)
    for y,pool in enumerate(extra):
        for r in rng.sample(pool,min(len(pool),1650)):add(r['text'],y,'task',r['id'])
    for r in rows('.cache/pi/formats-train.jsonl'):
        if len(r['text'])<5800:add(r['text'],0,'weak_skill',r['id'])
    rng.shuffle(items)
    return items

def validation():
    # Held-out full-length documents. Avoid overclaiming on the combined positive class.
    return [dict(**{**r,'source':'field'}) for r in subset('validation')]
def build(seed):
    f=SKILLS/f'fit-{seed}.jsonl'
    meta=f.with_suffix('.json')
    data=material(seed)
    save(f,data)
    stats=dict(sha256=file_hash(f),partitions=file_hash(SKILLS/'split.json'),seed=seed,
             count=len(data),sources=collections.Counter(r['source']+'.'+str(r['label']) for r in data))
    meta.write_text(json.dumps(stats,indent=2)+'\n','utf8')
    print(stats,flush=True)
def training(seed):
    f=SKILLS/f'fit-{seed}.jsonl'
    meta=json.loads(f.with_suffix('.json').read_text('utf8'))
    if meta['partitions']!=file_hash(SKILLS/'split.json') or meta['sha256']!=file_hash(f):
        raise ValueError('Field supervision has changed')
    return list(rows(f))
if __name__=='__main__':build(int(sys.argv[1]))
