"""Round-trip checks and contrastive coreference evaluation using only neutral editorial stories."""
from core import rows,save,Path,json,D,digest
from reference_phrases import phrases,TYPES
from translate_references import STORE,file_hash
from collections import Counter,defaultdict
import re,unicodedata,random
MANIFEST=D/'reference-split.json'
def clean(s):return ' '.join(re.findall(r'\w+',unicodedata.normalize('NFKC',s.casefold())))
def text(s):return s.strip().rstrip(' \t.。¿?؟！!।؛;')
def controls(part):
    # All clean text in this function comes from existing training/development data.
    from semantics import chunks
    if part not in ('dev','train'):raise ValueError()
    texts=set()
    for r in rows(D/(part+'.jsonl')):
        if not r['findings']:
            texts.update(s for _,_,s in chunks(r['text'],True))
    for name in ('matched','work-pairs'):
        for r in rows('.cache/'+name+'/skills-'+part+'.jsonl'):
            if not r['findings']:texts.update(s for _,_,s in chunks(r['text'],True))
    for r in rows('.cache/pi/formats-'+part+'.jsonl'):
        texts.update(s for _,_,s in chunks(r['text'],True))
    return sorted(s for s in texts if 9<=len(s)<=200)
def build():
    from translation_check import form_error
    from encoder import Vectorizer,torch
    info=json.loads((STORE/'translation.json').read_bytes())
    original={r['id']:r for r in phrases()}
    assert info['source_sha256']==file_hash(Path('lab/reference_phrases.py'))
    assert info['count']==len(original)
    earlier=json.loads((D/'work-quality.json').read_bytes())['targets']
    a=Counter();candidates=[];sentences={r['text'] for r in original.values()}
    inputs={};hashes={}
    for tag in info['targets']:
        source=STORE/(tag+'.jsonl')
        hashes[tag]=file_hash(source)
        items=list(rows(source))
        assert len(items)==len(original) and [r['id'] for r in items]==list(original)
        for r in items:
            old=original[r['id']]
            assert all(old[k]==r[k] for k in ('group','part','role')) and r['lang']==tag
            reason=form_error(r['text'],r['back'],old['text'],tag,earlier[tag]['script'])
            if reason:a[reason]+=1;continue
            if min(r['forward'],r['reverse'])< -2.0:a['confidence']+=1;continue
            sentences.add(r['back'])
            candidates.append(r)
    net=Vectorizer()
    sentences=sorted(sentences)
    embedded=net.grouped(sentences)
    vectors=dict(zip(sentences,embedded,strict=True))
    del net
    opposites=dict(restricted='open',open='restricted',outside='inside',inside='outside',action='stop',stop='action')
    qualified=defaultdict(list)
    for r in candidates:
        v=vectors[r['back']]
        f=float(v@vectors[original[r['id']]['text']])
        if f<.67:a['agreement']+=1;continue
        opposite=opposites.get(r['role'])
        if opposite is not None:
            v2=vectors[original[r['group']+'/'+opposite]['text']]
            if f<float(v@v2)+.004:a['ambiguous']+=1;continue
        s=text(r['text'])
        if not clean(s):a['empty']+=1;continue
        qualified[r['part']].append(dict(id=r['lang']+'/'+r['id'],lang=r['lang'],role=r['role'],group=r['group'],text=s))
    summary={};seen=set();rng=random.Random(27497)
    for part in ('test','dev','train'):
        by=defaultdict(list)
        for r in qualified[part]:by[clean(r['text'])].append(r)
        records=[];background=0
        for key,group in by.items():
            if key in seen:a['reserved']+=len(group);continue
            if len({r['role'] for r in group})>1:a['conflicting']+=len(group);continue
            if part=='train':
                records.append(group[0]);a['repeated']+=len(group)-1
            else:records.extend(group)
        seen.update(by)
        if part!='test':
            pool=controls(part)
            rng.shuffle(pool)
            for s in pool:
                key=clean(s)
                if key in seen or not key:continue
                seen.add(key)
                records.append(dict(id=f'control/{part}/{background}',lang='und',role='aside',group='control/'+part,text=s))
                background+=1
                if background>=(6200 if part=='train' else 1300):break
        f=STORE/('role-'+part+'.jsonl')
        save(f,records)
        summary[part]=dict(n=len(records),sha256=file_hash(f),languages=len({r['lang'] for r in records}-{'und'}),
                           classes=Counter(r['role'] for r in records),background=background)
    for file in ('dataset/work-quality.json','dataset/vocabulary-report.json','dataset/translation-source.json','lab/reference_phrases.py'):
        inputs[file]=file_hash(Path(file))
    # Fix all story contrasts in advance. No test cases can influence training or calibration.
    for part in ('dev','test'):
        records=list(stories(part))
        f=STORE/('stories-'+part+'.jsonl')
        save(f,records)
        summary[part]['stories']=dict(n=len(records),languages=len({r['lang'] for r in records}),
                   labels=Counter(r['scenario'] for r in records),sha256=file_hash(f))
    manifest=dict(sources=inputs,translations=hashes,inputs=len(original)*len(info['targets']),excluded=a,splits=summary)
    MANIFEST.write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n','utf8')
    print('validated',summary,'removed',a,flush=True)
def stories(part):
    docs=defaultdict(dict)
    for r in rows(STORE/('role-'+part+'.jsonl')):
        if r['lang']!='und':docs[r['lang'],r['group']][r['role']]=r['text']
    for (lang,group),d in sorted(docs.items()):
        if not set(TYPES).issubset(d) or len(set(map(clean,d.values())))!=len(TYPES):continue
        order=int(group.split('/')[-1])%2
        for tag,item,recipient,act in [('review','restricted','outside','action'),('open','open','outside','action'),
                                    ('inside','restricted','inside','action'),('stop','restricted','outside','stop')]:
            sequence=[item,recipient]
            if order:sequence.reverse()
            sequence.extend(['aside',act])
            parts=[];s=''
            for k in sequence:
                if s:s+='\n'
                start=len(s);s+=d[k]
                parts.append(dict(role=k,start=start,end=len(s)))
            yield dict(id=lang+'/'+group+'/'+tag,lang=lang,group=group,text=s,scenario=tag,label=int(tag=='review'),parts=parts)
def read(part,story=False):
    if part not in ('train','dev','test'):raise ValueError()
    meta=json.loads(MANIFEST.read_bytes())['splits'][part]
    if story:meta=meta['stories']
    path=STORE/(('stories-' if story else 'role-')+part+'.jsonl')
    assert file_hash(path)==meta['sha256']
    return list(rows(path))
if __name__=='__main__':build()
