"""Build a training-only extension for the shared Yandere role and retrieval models."""
import json,sys,collections
from pathlib import Path
from editorial_roles import phrases
from extended_roles import expanded,META as PREVIOUS
from reference_data import read,clean,text,MANIFEST,file_hash,STORE
from core import rows,save,D
SOURCE=Path('.cache/editorial-roles')
DATA=SOURCE/'train.jsonl'
META=D/'reference-editorial.json'
ROLES=STORE/'related-d'
ROUTER=STORE/'router-b'
def reserved():
    # Keep original training examples, all held-out roles, the two additional
    # diagnostic corpora and all prior source phrases out of this augmentation.
    from context_check import PROBES
    from mixed_context import FILLER
    from reference_phrases import phrases as base
    from role_expansion import phrases as extra
    phrases_=list(base())+list(extra())+expanded('train')+read('dev')+read('test')
    return ({clean(r['text']) for r in phrases_}|{clean(p) for line in PROBES.values() for p in line.split('|')}|
            {clean(p) for p in FILLER})
def build():
    if META.exists() or DATA.exists():raise FileExistsError('Keep previous inputs')
    from translation_check import form_error
    from encoder import Vectorizer
    info=json.loads((SOURCE/'translation.json').read_bytes())
    original={r['id']:r for r in phrases()}
    assert info['source_sha256']==file_hash(Path('lab/editorial_roles.py')) and len(original)==info['count']
    earlier=json.loads((D/'work-quality.json').read_bytes())['targets']
    unavailable=reserved()
    excluded=collections.Counter()
    words=set(r['text'] for r in original.values())
    candidates=[]
    hashes={}
    for lang in info['targets']:
        source=SOURCE/(lang+'.jsonl')
        hashes[lang]=file_hash(source)
        data=list(rows(source))
        assert [x['id'] for x in data]==list(original)
        for r in data:
            src=original[r['id']]
            assert all(src[k]==r[k] for k in ('group','part','role')) and r['lang']==lang and r['part']=='train'
            reason=form_error(r['text'],r['back'],src['text'],lang,earlier[lang]['script'])
            if reason:excluded[reason]+=1;continue
            if min(r['forward'],r['reverse'])< -2.0:excluded['confidence']+=1;continue
            v=clean(r['text'])
            if not v:excluded['empty']+=1;continue
            if v in unavailable or clean(src['text']) in unavailable:excluded['reserved']+=1;continue
            candidates.append(r)
            words.add(r['back'])
    words=sorted(words)
    net=Vectorizer()
    vectors=dict(zip(words,net.grouped(words),strict=True))
    other={'restricted':'open','outside':'inside','action':'stop'}
    other.update({b:a for a,b in other.items()})
    grouped=collections.defaultdict(list)
    for r in candidates:
        v=vectors[r['back']]
        sim=float(v@vectors[original[r['id']]['text']])
        if sim<.70:excluded['agreement']+=1;continue
        opposite=other.get(r['role'])
        if opposite:
            foil=vectors[original[r['group']+'/'+opposite]['text']]
            if sim<float(v@foil)+.02:excluded['ambiguous']+=1;continue
        grouped[clean(text(r['text']))].append(r)
    result=[]
    for group in grouped.values():
        if len({r['role'] for r in group})>1:excluded['conflict']+=len(group);continue
        excluded['repeat']+=len(group)-1
        chosen=max(group,key=lambda r:r['forward']+r['reverse'])
        result.append(dict(id=chosen['lang']+'/'+chosen['id'],lang=chosen['lang'],role=chosen['role'],
                           group=chosen['group'],text=text(chosen['text'])))
    assert not unavailable.intersection(clean(r['text']) for r in result)
    assert len(result)==len({clean(r['text']) for r in result})
    assert len(result)+sum(excluded.values())==len(original)*len(info['targets'])
    save(DATA,result)
    meta=dict(inputs=len(result)+sum(excluded.values()),parent=file_hash(PREVIOUS),languages=len({r['lang'] for r in result}),
              classes=collections.Counter(r['role'] for r in result),excluded=excluded,translations=hashes,n=len(result),
              sources={p.as_posix():file_hash(p) for p in (Path('lab/editorial_roles.py'),Path('lab/context_check.py'),
                        Path('lab/mixed_context.py'),Path('lab/editorial_data.py'),SOURCE/'translation.json',DATA)})
    META.write_text(json.dumps(meta,sort_keys=True,indent=2)+'\n','utf8')
    print({k:v for k,v in meta.items() if k not in ('translations','sources')},flush=True)
def editorial(part,story=False):
    base=expanded(part,story)
    if (part,story)!=('train',False):return base
    m=json.loads(META.read_bytes())
    assert m['parent']==file_hash(PREVIOUS)
    assert all(file_hash(Path(p))==h for p,h in m['sources'].items())
    more=list(rows(DATA))
    assert len(more)==m['n'] and not reserved().intersection(clean(r['text']) for r in more)
    return base+more
def train():
    import train_roles
    train_roles.read=editorial
    train_roles.MANIFEST=META
    train_roles.train(seed=83772,run=ROLES.name,layers=11,epochs=5)
def train_router():
    import train_router as rt
    rt.expanded=editorial
    rt.META=META
    rt.PLACE=ROUTER
    rt.train()
if __name__=='__main__':
    if '--build' in sys.argv:build()
    if '--train' in sys.argv:train()
    if '--router' in sys.argv:train_router()
