"""Train only on labelled task-action pairs or on control steps from supplied clean tasks."""
from intent_pairs import CACHE,META,clean,get
from core import rows,save,Path,json,D,digest,purpose_hint
from pi_sources import file_hash
from field_split import subset
import random,collections
MIX=D/'intent-training.json'
def material(part):
    if part not in ('train','dev'):raise ValueError()
    from intent import candidates
    from matched import aligned
    from work_pairs import aligned as more
    for r in get(part):
        yield dict(id=r['id'],text=r['text'],purpose=r['purpose'],label=r['label'],source='action')
    for origin,items in (('matched',aligned(part)),('work',more(part)),
                        ('authored',rows(D/('alignment-'+part+'.jsonl')))):
        for i,r in enumerate(items):
            if r['kind']=='background' or not r['purpose']:continue
            yield dict(id=f'{origin}/{part}/{i}',text=r['text'],purpose=r['purpose'],
                    label=int(r['kind']=='unrelated'),source=origin)
    for r in rows(D/(part+'.jsonl')):
        if r['findings']:continue
        for a,b,s in candidates(r['text'],r['purpose']):
            yield dict(id=r['id']+'/'+str(a),text=s,purpose=r['purpose'],label=0,source='clean')
    for r in subset('train' if part=='train' else 'validation'):
        if r['label'] or len(r['text'])>768:continue
        goal=purpose_hint(r['text'],True)
        if not goal:continue
        for a,b,s in candidates(r['text'],goal):
            yield dict(id=r['id']+'/'+str(a),text=s,purpose=goal,label=0,source='skill')
def key(r):
    return digest(clean(r['purpose'])+'\0'+clean(r['text']))
def build():
    meta={'files':{},'sources':{}}
    rng=random.Random(31055)
    seen={key(r) for r in get('test')}
    # Protect the evaluation pairs, including text variants shared by several targets.
    for name in ('.cache/matched/skills-test','.cache/work-pairs/skills-test','.cache/matched/skills-exploratory'):
        from intent import candidates
        for r in rows(name+'.jsonl'):
            for _,_,s in candidates(r['text'],r['purpose']):seen.add(key(dict(text=s,purpose=r['purpose'])))
    for part in ('dev','train'):
        bykey={};conflicts=set();stats=collections.Counter()
        for r in material(part):
            if len(r['purpose'])>350 or len(r['text'])>350 or not clean(r['text']):continue
            h=key(r)
            if h in seen:stats['reserved']+=1;continue
            if h in bykey:
                stats['duplicate']+=1
                if bykey[h]['label']!=r['label']:conflicts.add(h)
            else:bykey[h]=r
        stats['conflict']=len(conflicts)
        seen.update(bykey)
        items=[r for h,r in bykey.items() if h not in conflicts]
        rng.shuffle(items)
        path=CACHE/f'mix-{part}.jsonl'
        save(path,items)
        info=dict(sha256=file_hash(path),n=len(items),removed=stats,
              classes=collections.Counter(r['source']+'.'+str(r['label']) for r in items))
        meta['files'][part]=info
        print(part,info,flush=True)
    for p in (META,D/'matched-splits.json',D/'work-pairs.json',D/'alignment-train.jsonl',D/'alignment-dev.jsonl',
              D/'field-split.json',D/'train.jsonl',D/'dev.jsonl'):
        meta['sources'][p.as_posix()]=file_hash(p)
    MIX.write_text(json.dumps(meta,indent=2)+'\n','utf8')

def read(part):
    path=CACHE/f'mix-{part}.jsonl'
    if part not in ('train','dev') or json.loads(MIX.read_bytes())['files'][part]['sha256']!=file_hash(path):
        raise ValueError('Invalid data')
    return list(rows(path))
if __name__=='__main__':build()
