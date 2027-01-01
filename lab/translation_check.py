"""Independent language and script checks plus back-translation agreement.
These are automatic checks. They do not certify fluency or a supported language.
"""
from core import rows,save,Path,json,digest
from mt_fetch import LOCAL,file_hash
from parallel_topics import topics
from translate_topics import STORE
from collections import Counter,defaultdict
import argparse,requests,regex,sys,re,functools,unicodedata
sys.path.insert(0,str(Path('.cache/lid_lib').resolve()))
import fasttext,pycountry
DATA=Path('.cache/matched')
U='https://raw.githubusercontent.com/unicode-org/cldr-json/48.0.0/cldr-json/'
REFERENCE={
    'likelySubtags.json':(U+'cldr-core/supplemental/likelySubtags.json','38345946ad457213fb39e9645ab50f36b61681bf674b2eef2979a3b58d04afc8'),
    'languages.json':(U+'cldr-localenames-full/main/de/languages.json','86f24c579d26d91e0a8176f2b2509bb224c97a538097d2cfa197f310c2c2b5b1'),
    'glotv4.bin':('https://huggingface.co/cis-lmu/glotlid/resolve/239893c93463dda1119e118891efe60ccf0062bf/model_v4.bin','8885cf6216d3da75aa684fd9f829737f54dc6f26ad865fd1eca85cdbc1358e3c'),
    'lid.176.bin':('https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin','7e69ec5451bc261cc7844e49e4792a85d7f09c06789ec800fc4a44aec362764e')}
def reference():
    for name,(url,h) in REFERENCE.items():
        f=LOCAL/name
        if not f.exists():
            r=requests.get(url,timeout=(12,120));r.raise_for_status()
            if len(r.content)>800_000_000:raise ValueError('oversized resource')
            f.write_bytes(r.content)
        if file_hash(f)!=h:raise ValueError(name)
    return (json.loads((LOCAL/'likelySubtags.json').read_text('utf8'))['supplemental']['likelySubtags'],
            json.loads((LOCAL/'languages.json').read_text('utf8'))['main']['de']['localeDisplayNames']['languages'],
            (fasttext.load_model(str(LOCAL/'lid.176.bin')),fasttext.load_model(str(LOCAL/'glotv4.bin'))))
def script_of(tag,likely):
    k,*rest=tag.split('_')
    if rest and len(rest[0])==4:return rest[0]
    val=likely.get(tag.replace('_','-'),likely.get(k))
    return val.split('-')[1] if val else {'gom':'Deva','prs':'Arab','quh':'Latn','tlh':'Latn','sh':'Latn'}.get(k)
@functools.lru_cache(maxsize=120)
def letters(code):
    ids={'Hans':['Han'],'Hant':['Han'],'Jpan':['Han','Hiragana','Katakana'],'Kore':['Hangul','Han']}.get(code,[code])
    return regex.compile('|'.join(r'\p{Script='+c+'}' for c in ids))
def has_script(text,code):
    if not code:return False
    chars=[c for c in text if c.isalpha()]
    return bool(chars) and sum(bool(letters(code).fullmatch(c)) for c in chars)>=len(chars)*.80
def simple(s):
    return ' '.join(regex.findall(r'\w+',unicodedata.normalize('NFKC',s.casefold())))
def clean(s):
    return s.strip().rstrip(' .!?。！？।؟')
def language_id(tag,records,detector):
    # Only training topics are used to estimate language identity. The test
    # documents do not participate in this gate.
    samples=[r for r in records if r['part']=='train']
    target={'fil':'tl','zh':'zh','nn':'nn'}.get(tag.split('_')[0],tag.split('_')[0])
    a=tag.split('_')[0]
    iso=pycountry.languages.get(alpha_2=a) if len(a)==2 else None
    ids={a} if iso is None else {iso.alpha_3}
    ids.update({'zh':['cmn'],'ar':['arb'],'fa':['pes'],'no':['nob'],'uz':['uzn'],'ms':['zsm'],'fil':['tgl']}.get(a,[]))
    observed=Counter();wide=Counter()
    for i in range(0,len(samples),4):
        text=' '.join(s for r in samples[i:i+4] for s in r['parts'])
        for net,tally in zip(detector,(observed,wide)):
            pred,prob=net.predict(' '.join(text.split()))
            if pred and prob[0]>=.45:tally[pred[0].removeprefix('__label__').split('_')[0]]+=1
    # In the extended inventory require the specific ISO code. Keep both
    # independent measurements to expose cases with conflicting language IDs.
    compact=observed[target]>=4
    broader=sum(wide[k] for k in ids)>=4
    contradicted=any(v>=4 and k not in ids for k,v in wide.items())
    return ((compact and not contradicted) or broader,
            dict(fasttext=dict(observed),glotlid=dict(wide),compact=compact,broader=broader))
def form_error(text,back,orig,tag,script):
    if not (4<=len(text)<=240 and 4<=len(back)<=215):return 'length'
    if any(c in text+back for c in ('\x00','<2','\ufffd','<unk>','\n','\r')):return 'decode'
    if re.search(r'(.{2,24})\1\1',text) or re.search(r'(.{2,24})\1\1',back):return 'loop'
    if tag!='en' and simple(text)==simple(orig):return 'copy'
    if not has_script(text,script):return 'script'
    if not has_script(back,'Latn'):return 'back_script'
    return None

def assess(partial=False):
    likely,names,detector=reference()
    info=json.loads((STORE/'translation.json').read_text('utf8'))
    assert info['source_sha256']==file_hash(Path(__file__).with_name('parallel_topics.py'))
    ref={row['id']:row for row in topics()}
    values={};eligible={};sentences=set()
    for tag in info['targets']:
        f=STORE/(tag+'.jsonl')
        if not f.is_file() and partial:continue
        samples=list(rows(f))
        assert [x['id'] for x in samples]==list(ref)
        script=script_of(tag,likely)
        lid,obs=language_id(tag,samples,detector)
        values[tag]=dict(script=script,language_match=lid,language_votes=obs,
              source_sha256=file_hash(f),name=names.get(tag.replace('_','-'),names.get(tag.split('_')[0],tag)))
        keep=[]
        for r in samples:
            assert ref[r['id']]['part']==r['part'] and r['language']==tag
            r['parts']=list(map(clean,r['parts']))
            r['roundtrip']=list(map(clean,r['roundtrip']))
            problems=[form_error(x,y,z,tag,script) for x,y,z in zip(r['parts'],r['roundtrip'],ref[r['id']]['parts'],strict=True)]
            if any(problems):continue
            if len(set(map(simple,r['parts'])))!=3:continue
            keep.append(r)
            sentences.update(ref[r['id']]['parts'])
            sentences.update(r['roundtrip'])
        eligible[tag]=keep
        values[tag]['form_pass']=len(keep)
    print('translations',len(values),'language matches',sum(v['language_match'] for v in values.values()),
          'form pass',sum(map(len,eligible.values())),'distinct phrases',len(sentences),flush=True)
    if partial:
        print('sample',[(k,v['language_match'],v['form_pass'],v['script']) for k,v in list(values.items())[:26]])
        return
    from encoder import vectors
    vocab=sorted(sentences)
    embs=dict(zip(vocab,vectors(vocab,'roundtrip').numpy()))
    groups=defaultdict(list)
    for tag,items in eligible.items():
        for r in items:
            sims=[round(float(embs[s].dot(embs[b])),5) for s,b in zip(ref[r['id']]['parts'],r['roundtrip'],strict=True)]
            if min(sims)<.68 or sum(sims)/3<.78:continue
            x=dict(topic=r['id'],language=tag,part=r['part'],parts=r['parts'],scores=sims)
            groups[tag].append(x)
    # Quarantine collisions across partitions, including misidentified copies.
    seen=defaultdict(set)
    for tag,items in groups.items():
        for r in items:
            for phrase in r['parts']:seen[simple(phrase)].add(r['part'])
    out=defaultdict(list)
    for tag,v in values.items():
        acceptable=[r for r in groups[tag] if all(len(seen[simple(s)])==1 for s in r['parts'])]
        counts=Counter(r['part'] for r in acceptable)
        v['counts']=dict(counts)
        v['tier']='matched' if v['language_match'] and counts['train']>=8 else ('exploratory' if acceptable else 'insufficient')
        if v['tier']=='matched':
            for r in acceptable:out[r['part']].append(r)
        elif acceptable:
            out['exploratory'].extend(r for r in acceptable if r['part']=='test')
    DATA.mkdir(exist_ok=True,parents=True)
    files={}
    for part in ('train','dev','test','exploratory'):
        f=DATA/(part+'.jsonl')
        save(f,out[part])
        files[part]=dict(sha256=file_hash(f),topics=len(out[part]),languages=len({r['language'] for r in out[part]}))
    report=dict(inputs=info,reference=REFERENCE,tiers=Counter(v['tier'] for v in values.values()),targets=values,files=files)
    for target in (DATA/'quality.json',Path('dataset/translation-quality.json')):
        target.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n','utf8')
    print(report['tiers'],files)
if __name__=='__main__':assess('--partial' in sys.argv)
