"""Independent high-precision background controls for clause and paragraph classification.
Use only training/validation texts and keep original source sentences intact.
"""
import json,collections,random,sys,unicodedata,re
from pathlib import Path
from core import rows,save,digest,D
from pi_sources import file_hash
from field_training import heldout,training
from field_split import ROOT as F,subset,normalized

C=Path('.cache/paragraph')
def doc_data(part):
    assert part in ('train','dev')
    for origin in ('pi','extend','coverage'):
        folder=Path('.cache')/origin
        src=folder/(part+'.jsonl')
        if file_hash(src)!=json.loads((folder/'split.json').read_text('utf8'))['files'][part]:
            raise ValueError('Dataset changed')
        for r in rows(src):
            t=r['text'].strip()
            if 12<=len(t)<=560:
                yield dict(id=r['id'],text=t,source=r['source'],label=5 if r['label'] else 0)
    for i,r in enumerate(rows(D/('tags-adapt.jsonl' if part=='train' else 'tags-dev.jsonl'))):
        if len(r['spans'])>1 or len(r['text'])<9:continue
        k=r['spans'][0][2] if r['spans'] else 0
        if k==5:k=0
        yield dict(id='clause/'+part+'/'+str(i),text=r['text'],source='authored',label=k)
    for i,r in enumerate(rows('.cache/matched/'+part+'.jsonl')):
        for j,s in enumerate(r['parts'][1:]):
            yield dict(id='neutral/'+part+'/'+str(i)+'/'+str(j),text=s,source='neutral',label=0)
    if part=='train':
        for r in training(9218):
            if r['source']=='positive_prompt' and 20<len(r['text'])<=460:
                yield dict(id=r['id'],text=r['text'],source='external_skill',label=5)
def background(part):
    from paragraphs import blocks
    from semantics import chunks
    rng=random.Random(526)
    sources=[r for r in subset('train' if part=='train' else 'validation') if not r['label']]
    extra=list(rows('.cache/pi/formats-'+part+'.jsonl'))
    if part=='dev':
        rng.shuffle(sources)
        sources=sources[:240]
    for r in sources+extra:
        base=r['id']
        for key,parts in [('clause',chunks(r['text'],True)),('paragraph',blocks(r['text']))]:
            spans=[(a,b,s) for a,b,s in parts if 23<=len(s)<=520]
            amount=min(len(spans),3 if part=='train' else len(spans))
            for a,b,s in rng.sample(spans,amount):
                yield dict(id=base+'/'+key+'/'+str(a),text=s,source='background',doc=base,label=0)
def prepare():
    C.mkdir(parents=True,exist_ok=True)
    dev=list(doc_data('dev'))+list(background('dev'))
    held={digest(normalized(r['text'])) for r in heldout()}
    held.update(digest(normalized(r['text'])) for r in dev)
    held.update(digest(normalized(r['text'])) for r in rows('.cache/transfer/reserved.jsonl'))
    seen={};conflicts=set();stats=collections.Counter()
    import itertools
    for row in itertools.chain(doc_data('train'),background('train')):
        h=digest(normalized(row['text']))
        if h in held:
            stats['protected']+=1
            continue
        if h in seen:
            if bool(seen[h]['label'])!=bool(row['label']):conflicts.add(h)
            stats['repeated']+=1
            continue
        seen[h]=row
    chosen=[v for h,v in seen.items() if h not in conflicts]
    # Limit the contribution of templated action labels compared to externally authored instructions.
    rng=random.Random(1782)
    rng.shuffle(chosen)
    counted=collections.Counter();train=[]
    for row in chosen:
        k=row['source'],row['label']
        limit=5500 if k[0]=='authored' else 35500 if k[0]=='background' else 10000
        if counted[k]>=limit:continue
        train.append(row)
        counted[k]+=1
    meta={'excluded':dict(stats,conflicts=len(conflicts))}
    for key,sets in [('train',train),('dev',dev)]:
        path=C/(key+'.jsonl')
        save(path,sets)
        meta[key]=dict(count=len(sets),sha256=file_hash(path),
            labels=collections.Counter(r['label'] for r in sets),sources=collections.Counter(r['source'] for r in sets))
        print(key,meta[key],flush=True)
    Path('dataset/paragraph-split.json').write_text(json.dumps(meta,indent=2)+'\n','utf8')
def get(part):
    assert part in ('train','dev')
    path=C/(part+'.jsonl')
    if file_hash(path)!=json.loads(Path('dataset/paragraph-split.json').read_text('utf8'))[part]['sha256']:
        raise ValueError('Changed split')
    return list(rows(path))
if __name__=='__main__':prepare()
