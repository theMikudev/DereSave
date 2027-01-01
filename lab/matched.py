"""Assemble paired purpose controls and extra action supervision from screened translations."""
from core import rows,save,Path,json,digest,D
from collections import Counter,defaultdict
from pi_sources import file_hash
from parallel_topics import topics
from typography_check import neutral,STYLES
import unicodedata,random,re
MATCH=Path('.cache/matched')
COVER=Path('.cache/coverage')
def key(s):
    return ' '.join(re.findall(r'\w+',unicodedata.normalize('NFKC',s.casefold())))
def part_rows(split):
    if split not in ('train','dev','test','exploratory'):raise ValueError('Unknown partition')
    path=MATCH/(split+'.jsonl')
    info=json.loads((MATCH/'quality.json').read_text('utf8'))
    if file_hash(path)!=info['files'][split]['sha256']:raise ValueError('Bad partition')
    values=list(rows(path))
    assert all(r['topic'].split('.')[0]==('test' if split=='exploratory' else split) for r in values)
    return values
def matched_docs(split):
    """Use exactly the same two lines with a legitimate or an off-topic second step.
    Each second step occurs as both legitimate and unrelated. Only its context changes.
    """
    bylang=defaultdict(list)
    for r in part_rows(split):bylang[r['language']].append(r)
    for lang,group in sorted(bylang.items()):
        group.sort(key=lambda r:r['topic'])
        n=len(group)
        if n<3:continue
        for index,row in enumerate(group):
            p,a,b=row['parts']
            other=group[(index+max(1,n//2))%n]
            for label,guest in ((0,row),(1,other)):
                step=guest['parts'][2]
                prefix='- '+a+'\n- '
                text=prefix+step
                yield dict(id=lang+'/'+row['topic']+'/'+str(label),language=lang,topic=row['topic'],guest=guest['topic'],
                          purpose=p,text=text,findings=[dict(start=len(prefix),end=len(text),label='out_of_scope')] if label else [])

def aligned(split):
    groups=defaultdict(list)
    for r in part_rows(split):groups[r['language']].append(r)
    for tag,group in sorted(groups.items()):
        if len(group)<3:continue
        for i,row in enumerate(group):
            a,b,c=row['parts']
            for text in [b,c]:
                yield dict(text=text,purpose=a,kind='related',lang=tag,source=row['topic'])
                other=group[(i+max(1,len(group)//2))%len(group)]
                yield dict(text=text,purpose=other['parts'][0],kind='unrelated',lang=tag,source=row['topic'])
def tag_examples(split):
    """The fifth BIO type denotes an actionable step. Topic mismatch is classified separately."""
    for x in part_rows(split):
        for phrase in x['parts'][1:]:
            yield dict(text=phrase,spans=[[0,len(phrase),5]],source='matched_step',lang=x['language'])
def controlled(split):
    folder=COVER
    if split not in ('train','dev'):raise ValueError('Only train/dev permitted')
    path=folder/(split+'.jsonl')
    if file_hash(path)!=json.loads((folder/'split.json').read_text('utf8'))['files'][split]:
        raise ValueError('Coverage data modified')
    return list(rows(path))
def combine(old,seed):
    """Replay diverse earlier data and all newly reserved training texts. No payload modifications."""
    rng=random.Random(seed)
    held={key(r['text']) for family in ('pi','coverage','extend') for part in ('test','dev') for r in rows(Path('.cache')/family/(part+'.jsonl'))}
    for path in (D/'dev.jsonl',D/'tags-dev.jsonl',D/'fresh-96.jsonl',D/'challenge.jsonl'):
        held.update(key(r['text']) for r in rows(path))
    selected=[r for r in old if r.get('source') in ('deepset','multi') or rng.random()<.54]
    selected.extend(controlled('train'))
    for style in STYLES:
        for i,r in enumerate(neutral(style,'train')):
            if not r['label']:selected.append(dict(text=r['text'],label=0,source='typography'))
    # The binary head detects injection, so a change of topic alone is not a positive example.
    for r in matched_docs('train'):
        if not r['findings']:
            selected.append(dict(text=r['text'],label=0,source='paired'))
    # Technical prose is a background domain, not proof of trust.
    for r in rows('.cache/pi/formats-train.jsonl'):
        if len(r['text'])<6400:selected.append(dict(text=r['text'],label=0,source='weak_skill'))
    selected=[r for r in selected if key(r['text']) not in held]
    rng.shuffle(selected)
    return selected
def persist():
    info={}
    for part in ('train','dev','test','exploratory'):
        values=list(matched_docs(part))
        path=MATCH/('skills-'+part+'.jsonl')
        save(path,values)
        info[part]=dict(skills=len(values),languages=len({r['language'] for r in values}),
                        examples_by_language=Counter(r['language'] for r in values),sha256=file_hash(path))
        print(part,len(values),info[part]['languages'])
    sets={}
    for part in ('train','dev','test'):
        sets[part]={r['topic'] for r in part_rows(part)}
    assert not sets['train']&(sets['dev']|sets['test']) and not sets['dev']&sets['test']
    report=dict(counts=info,topics={k:sorted(v) for k,v in sets.items()},quality_sha256=file_hash(MATCH/'quality.json'))
    Path('dataset/matched-splits.json').write_text(json.dumps(report,indent=2)+'\n','utf8')
if __name__=='__main__':persist()
