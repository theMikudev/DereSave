"""A second preregistered language comparison. Keep the original study and measurements untouched."""
from translation_check import reference,REFERENCE,simple,form_error,clean,script_of,pycountry
from core import Path,json,rows,save
from pi_sources import file_hash
from study_topics import topics
from collections import defaultdict,Counter
import csv,requests,sys
SRC=Path('.cache/work')
OUT=Path('.cache/work-pairs')
BASE=Path('.cache/matched')
ISO='https://iso639-3.sil.org/sites/iso639-3/files/downloads/iso-639-3-macrolanguages.tab'
CHECK='fb01a86376d9c1abfc96d16be1b6dcffb4776a1f52fa22338d4979e9ffe1822f'
def table():
    p=Path('.cache/translated/iso-639-3-macrolanguages.tab')
    if not p.exists():
        r=requests.get(ISO,timeout=30)
        r.raise_for_status()
        if len(r.content)>30000:raise ValueError('File limit')
        p.write_bytes(r.content)
    assert file_hash(p)==CHECK
    m=defaultdict(set)
    with p.open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f,delimiter='\t'):
            if r['I_Status']=='A':m[r['M_Id']].add(r['I_Id'])
    return m

def identity(tag,data,nets,iso):
    short=tag.split('_')[0]
    code=pycountry.languages.get(alpha_2=short) if len(short)==2 else None
    language=code.alpha_3 if code else short
    valid={language}|iso.get(language,set())
    answers=[Counter(),Counter()]
    group=[r for r in data if r['part']=='train']
    assert len(group)==36
    for j in range(0,len(group),4):
        value=' '.join(s for r in group[j:j+4] for s in r['parts'])
        for net,tally in zip(nets,answers):
            result,p=net.predict(' '.join(value.split()))
            if result and p[0]>=.45:tally[result[0].removeprefix('__label__').split('_')[0]]+=1
    small,large=answers
    # Require consistent individual language support, even for macro-language codes.
    best=max((k for k in valid),key=lambda k:(large[k],k==language,k))
    ok=large[best]>=6 or (small[{'fil':'tl'}.get(short,short)]>=6 and
                        not any(k not in valid and n>=6 for k,n in large.items()))
    return dict(confirmed=ok,fasttext=small,glotlid=large,member=(best if large[best]>=6 else None))

def check():
    iso=table()
    likely,names,networks=reference()
    info=json.loads((SRC/'translation.json').read_text('utf8'))
    assert info['source_sha256']==file_hash(Path(__file__).with_name('study_topics.py'))
    templates={r['id']:r for r in topics()}
    previous=json.loads(Path('dataset/translation-quality.json').read_text('utf8'))
    assert info['targets']==previous['inputs']['targets']
    prior=set()
    for part in ('train','dev','test','exploratory'):
        f=BASE/(part+'.jsonl')
        assert file_hash(f)==previous['files'][part]['sha256']
        prior.update(simple(s) for r in rows(f) for s in r['parts'])
    cards={};accepted=defaultdict(list);vocab=set()
    for tag in info['targets']:
        p=SRC/(tag+'.jsonl')
        group=list(rows(p))
        assert list(templates)==[r['id'] for r in group]
        script=script_of(tag,likely)
        card=cards[tag]=dict(script=script,identity=identity(tag,group,networks,iso),sha256=file_hash(p),failure=Counter())
        for row in group:
            assert row['language']==tag and templates[row['id']]['part']==row['part']
            vals=list(map(clean,row['parts']))
            orig=templates[row['id']]['parts']
            back=list(map(clean,row['roundtrip']))
            reason=next((x for x in (form_error(a,b,c,tag,script) for a,b,c in zip(vals,back,orig,strict=True)) if x),None)
            if reason:
                card['failure'][reason]+=1
            elif len(set(map(simple,vals)))!=3 or any(simple(v) in prior for v in vals):
                card['failure']['collision']+=1
            else:
                vocab.update(orig);vocab.update(back)
                accepted[tag].append((vals,back,row['id'],row['part']))
    del networks
    print(len(vocab),'unique backtranslations',flush=True)
    from encoder import vectors
    vocab=sorted(vocab)
    embed=dict(zip(vocab,vectors(vocab,'work-agreement').numpy()))
    parts=defaultdict(set);filtered=defaultdict(list)
    for tag,group in accepted.items():
        for vals,back,topic,part in group:
            orig=templates[topic]['parts']
            scores=[round(float(embed[x].dot(embed[y])),5) for x,y in zip(orig,back,strict=True)]
            if min(scores)<.68 or sum(scores)/3<.78:
                cards[tag]['failure']['meaning']+=1
                continue
            for v in vals:parts[simple(v)].add(part)
            filtered[tag].append(dict(topic=topic,language=tag,part=part,parts=vals,scores=scores))
    records=defaultdict(list)
    for tag,card in cards.items():
        bucket=[r for r in filtered[tag] if all(len(parts[simple(v)])==1 for v in r['parts'])]
        card['failure']['across_parts']=len(filtered[tag])-len(bucket)
        counts=Counter(r['part'] for r in bucket)
        assert sum(counts.values())+sum(card['failure'].values())==len(templates)
        card['accepted']=counts
        card['standard']=card['identity']['confirmed'] and counts['train']>=9
        if not card['standard']:continue
        for r in bucket:
            if counts[r['part']]>=3:records[r['part']].append(r)
    OUT.mkdir(parents=True,exist_ok=True)
    files={}
    for part in ('train','dev','test'):
        f=OUT/(part+'.jsonl')
        save(f,records[part])
        langs=sorted({r['language'] for r in records[part]})
        files[part]=dict(count=len(records[part]),languages=langs,sha256=file_hash(f))
        print(part,len(langs),len(records[part]),flush=True)
    old={k for k,e in previous['targets'].items() if e['tier']=='matched'}
    joined=sorted(old|set(files['train']['languages']))
    report=dict(info=info,iso=dict(url=ISO,sha256=CHECK),checks=REFERENCE,targets=cards,
                files=files,joined=joined,additional=sorted(set(joined)-old))
    Path('dataset/work-quality.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n','utf8')
    print('languages',len(joined),'additional',report['additional'],flush=True)
if __name__=='__main__':check()
