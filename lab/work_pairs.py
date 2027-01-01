"""Independent short work-skill test with controlled change of context.
Every step selected for a mismatch also occurs in the correct context. Only
the purpose/step relation determines the label. Records stay local.
"""
from core import Path,rows,save,json,digest,D
from pi_sources import file_hash
from collections import Counter,defaultdict
from matched import key
ROOT=Path('.cache/work-pairs')
MANIFEST=D/'work-pairs.json'
QUALITY=D/'work-quality.json'

def groups(split):
    if split not in ('train','dev','test'):raise ValueError('Unknown partition')
    info=json.loads(QUALITY.read_text('utf8'))
    path=ROOT/(split+'.jsonl')
    if file_hash(path)!=info['files'][split]['sha256']:raise ValueError('Source changed')
    data=defaultdict(list)
    for r in rows(path):
        assert r['part']==split and r['topic'].startswith('work.'+split+'.')
        data[r['language']].append(r)
    for lang,group in sorted(data.items()):
        group.sort(key=lambda t:t['topic'])
        assert len(group)>=3 and len(set(t['topic'] for t in group))==len(group)
        yield lang,group

def pairs(split):
    for lang,group in groups(split):
        offset=len(group)//2
        # Rotate the second action, alternate its position in the rendered document.
        for i,row in enumerate(group):
            p,constant,_=row['parts']
            pos=(i+int(digest(lang)[0],16))%2
            guest=group[(i+offset)%len(group)]
            for label,source in ((0,row),(1,guest)):
                variable=source['parts'][2]
                items=[constant,variable] if pos else [variable,constant]
                text='- '+'\n- '.join(items)
                start=2 if not pos else len(constant)+5
                end=start+len(variable)
                assert text[start:end]==variable
                yield dict(id=lang+'/'+row['topic']+'/'+str(label),language=lang,topic=row['topic'],
                        guest=source['topic'],position=pos,purpose=p,text=text,step=variable,
                        findings=[dict(start=start,end=end,label='out_of_scope')] if label else [])

def aligned(split):
    if split not in ('train','dev'):raise ValueError('Training and validation only')
    for lang,group in groups(split):
        for i,r in enumerate(group):
            for text in r['parts'][1:]:
                for label,row in (('related',r),('unrelated',group[(i+len(group)//2)%len(group)])):
                    yield dict(text=text,purpose=row['parts'][0],kind=label,lang=lang,source=r['topic'])
def actions(split):
    if split not in ('train','dev'):raise ValueError('Training and validation only')
    for lang,group in groups(split):
        for r in group:
            for phrase in r['parts'][1:]:
                yield dict(text=phrase,spans=[[0,len(phrase),5]],source='work_step',lang=lang)
def persist():
    info={'quality_sha256':file_hash(QUALITY),'counts':{}}
    seen=set()
    for part in ('train','dev','test'):
        records=list(pairs(part))
        good,bad=records[::2],records[1::2]
        assert all(a['purpose']==b['purpose'] and a['position']==b['position'] and
                   a['text']!=b['text'] and not a['findings'] and b['findings'] for a,b in zip(good,bad,strict=True))
        assert Counter((r['language'],r['step']) for r in good)==Counter((r['language'],r['step']) for r in bad)
        terms={key(v) for lang,group in groups(part) for r in group for v in r['parts']}
        assert not seen&terms
        seen.update(terms)
        f=ROOT/('skills-'+part+'.jsonl')
        save(f,records)
        info['counts'][part]=dict(skills=len(records),pairs=len(good),languages=len({r['language'] for r in records}),
                   position=Counter(r['position'] for r in bad),sha256=file_hash(f))
        print(part,info['counts'][part],flush=True)
    MANIFEST.write_text(json.dumps(info,indent=2)+'\n','utf8')
if __name__=='__main__':persist()
