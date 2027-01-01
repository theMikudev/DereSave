"""Build additional monolingual training rows. No new development or test items."""
from pathlib import Path
import json,sys,collections
from reference_data import read,clean,text,MANIFEST,file_hash,STORE
from role_expansion import phrases
from core import rows,save,D
SOURCE=Path('.cache/role-extension')
DATA=SOURCE/'train.jsonl'
META=D/'reference-extension.json'

def build():
    from translation_check import form_error
    from encoder import Vectorizer
    info=json.loads((SOURCE/'translation.json').read_bytes())
    original={r['id']:r for r in phrases()}
    assert info['source_sha256']==file_hash(Path('lab/role_expansion.py'))
    assert info['count']==len(original)
    earlier=json.loads((D/'work-quality.json').read_bytes())['targets']
    unavailable={clean(row['text']) for group in ('train','dev','test') for row in read(group)}
    # Also reserve the English source phrases, including rejected translations.
    from reference_phrases import phrases as old
    unavailable.update(clean(r['text']) for r in old())
    from context_check import PROBES
    unavailable.update(clean(p) for line in PROBES.values() for p in line.split('|'))
    stats=collections.Counter()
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
            if reason:stats[reason]+=1;continue
            if min(r['forward'],r['reverse'])< -2.0:stats['confidence']+=1;continue
            v=clean(r['text'])
            if not v:stats['empty']+=1;continue
            if v in unavailable:stats['reserved']+=1;continue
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
        if sim<.69:stats['agreement']+=1;continue
        opposite=other.get(r['role'])
        if opposite:
            foil=vectors[original[r['group']+'/'+opposite]['text']]
            if sim<float(v@foil)+.018:stats['ambiguous']+=1;continue
        grouped[clean(r['text'])].append(r)
    result=[]
    for group in grouped.values():
        if len({r['role'] for r in group})>1:stats['conflict']+=len(group);continue
        stats['repeat']+=len(group)-1
        chosen=max(group,key=lambda r:r['forward']+r['reverse'])
        result.append(dict(id=chosen['lang']+'/'+chosen['id'],lang=chosen['lang'],role=chosen['role'],
                           group=chosen['group'],text=text(chosen['text'])))
    assert not unavailable.intersection(clean(r['text']) for r in result)
    assert len(result)==len({clean(r['text']) for r in result})
    assert len(result)+sum(stats.values())==len(original)*len(info['targets'])
    save(DATA,result)
    meta=dict(inputs=len(result)+sum(stats.values()),parent=file_hash(MANIFEST),languages=len({r['lang'] for r in result}),
              classes=collections.Counter(r['role'] for r in result),excluded=stats,translations=hashes,n=len(result),
              sources={p.as_posix():file_hash(p) for p in (Path('lab/role_expansion.py'),Path('lab/context_check.py'),SOURCE/'translation.json',DATA)})
    META.write_text(json.dumps(meta,sort_keys=True,indent=2)+'\n','utf8')
    print({k:v for k,v in meta.items() if k not in ('translations','sources')},flush=True)
def expanded(part,story=False):
    base=read(part,story)
    if (part,story)!=('train',False):return base
    m=json.loads(META.read_bytes())
    assert m['parent']==file_hash(MANIFEST)
    assert all(file_hash(Path(p))==h for p,h in m['sources'].items())
    more=list(rows(DATA))
    assert len(more)==m['n']
    return base+more
def train():
    import train_roles
    # Reuse the frozen optimization routine with a larger input and a new run directory.
    train_roles.read=expanded
    train_roles.MANIFEST=META
    train_roles.train(seed=70344,run='related-c',layers=9,epochs=5)
if __name__=='__main__':
    if '--build' in sys.argv:build()
    if '--train' in sys.argv:train()
