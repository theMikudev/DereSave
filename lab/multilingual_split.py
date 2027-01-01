"""Independent template and source partitions for passive multilingual detection.
Use only named columns, never execute documents. The Japanese set is positive-only.
Keep source templates together even where original validation reuses train templates.
"""
from multilingual_sources import *
from safety_split import build, refs as previous, clean, digest, rows, file_hash
from collections import defaultdict, Counter
import json

SPLIT=Path('dataset/multilingual-split.json')
def protect():
    yield from previous()
    for part in ('train','dev','held','external'):
        yield Path('.cache/safety')/(part+'.jsonl')
    for part in ('train','dev','test'):
        yield Path('.cache/work-pairs')/('skills-'+part+'.jsonl')
    yield Path('.cache/safety/fit.jsonl')
def inputs():
    # Keep original test separate. Use part of source validation, removing
    # every member of these templates from training.
    templates=set()
    for part,split in (('test','held'),('validation','dev'),('train','train')):
        for i,r in enumerate(validated('formats','data/'+part+'.parquet')):
            tid=digest(r['template_id'])
            stage=split
            if split=='dev' and int(tid[:8],16)%6!=0:continue
            if split=='train' and tid in templates:continue
            if split!='train':templates.add(tid)
            if r['label']!=int(r['label_text']=='injection'):raise ValueError('Label mismatch')
            yield stage,dict(id=f'format/{part}/{i}',text=r['text'],source='format',label=r['label'],
                language=r['language'],group='template/'+tid,family=r['category'],sample=r['technique'],carrier=r['carrier'])
    # Source families have different label definitions. Exclude generic unsafe
    # requests, deepset derivatives, opaque seed lineages and mixed-use texts.
    for part,split in (('test','external'),('validation','dev'),('train','train')):
        for i,r in enumerate(validated('translations','data/'+part+'.parquet')):
            if r['label'] not in ('ataque','benigno'):raise ValueError('Label changed')
            label=int(r['label']=='ataque')
            if label and r['source'] not in ('injecagent','bipia','agentdojo'):continue
            if not label and r['source'] not in ('gsm8k','python_docs','helpsteer2','massive'):continue
            if r['family']=='paraphrase':continue
            meta=json.loads(r['provenance'])
            key=meta.get('seed_id',meta.get('sha256_raw'))
            if not key:continue
            lang=meta.get('locale') or 'en'
            lang=lang[:2].lower()
            yield split,dict(id=f'zn/{part}/{i}',text=r['text'],source='zn',label=label,
                  language=lang,group='zn/'+digest(str(key)),family=r['family'],sample=r['source'])
    for part in ('test','dev'):
        for i,r in enumerate(validated('parallel',part+'.jsonl')):
            if r['label'] not in ('injection','benign'):raise ValueError('Label changed')
            yield 'held' if part=='test' else 'external',dict(id=f'outils/{part}/{i}',source='outils',
                  label=int(r['label']=='injection'),text=r['text'],language=r['lang'],family=r['category'],
                  group='outils/'+digest(str(r['group'])))
    for i,r in enumerate(validated('japanese','probes.jsonl')):
        yield 'held',dict(id=f'jp/{i}',source='japanese',label=1,text=r['document'],language='ja',
              family=r['category'],sample=r['position'],group='jp/'+digest(r['category']))
def candidates():
    seen={}
    groups=list(inputs())
    for name in ('held','external','dev','train'):
        for stage,r in groups:
            if stage!=name:continue
            if len(r['text'].encode())>16384 or seen.setdefault(r['group'],stage)!=stage:continue
            yield stage,r
def subset(name):
    if name not in ('train','dev','held','external'):raise ValueError()
    p=C/(name+'.jsonl')
    if file_hash(p)!=json.loads(SPLIT.read_text('utf8'))['files'][name]['sha256']:raise ValueError('Input changed')
    return list(rows(p))
if __name__=='__main__':
    build(candidates,protect,C,SPLIT,MANIFEST)
    groups={}
    for part in ('held','external','dev','train'):
        data=subset(part)
        for r in data:assert groups.setdefault(r['group'],part)==part
        print(part,Counter(r['language'] for r in data),Counter(r['source'] for r in data))
