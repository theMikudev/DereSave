"""Group aligned translations before splitting. Use neutral IDs and never print text."""
from coverage_sources import C, read, META
from pi_split import normalized,counts,exact_filter,HashingVectorizer,np
from core import rows,save,Path,json,digest
from pi_sources import file_hash
from collections import Counter,defaultdict
import re,random,unicodedata

LANGS=['original','zh','fr','de','hi','it','ja','pt','es','th','vi']
def protected():
    for part in ('train','dev','test'):
        for family in ('pi','extend'):
            f=Path('.cache')/family/(part+'.jsonl')
            m=json.loads((f.parent/'split.json').read_text('utf8'))
            if m['files'][part]!=file_hash(f):raise ValueError('Old split changed')
            yield from rows(f)
def random_group(text):
    p=int(digest('repeated/421'+normalized(text))[:8],16)%100
    return 'test' if p<15 else 'dev' if p<27 else 'train'
def gather():
    for r in read('ipi','all'):
        # Keep all translated items independent of selection because their
        # original sentence identifiers are not released. Report separately.
        part=random_group(r['text']) if r['language']=='en' else 'test'
        yield part,dict(id='ipi/'+r['id'],source='ipi',text=r['text'],kind=r['category'],lang=r['language'],label=int(r['label_id']))
    for part in ('train','test'):
        for i,r in enumerate(read('jbc',part)):
            x=r['prompt']
            group=part if part=='test' or random_group(x)=='train' else 'dev'
            yield group,dict(id=f'jbc/{part}/{i}',source='jbc',lang='en',text=x,kind=r['type'],label={'jailbreak':1,'benign':0}[r['type']])
    mapping={x['id']:p for p in ('train','dev','test') for x in rows('.cache/pi/'+p+'.jsonl') if x['source']=='deepset'}
    for part in ('train','test'):
        all_rows=list(read('parallel',part))
        width=len(all_rows)//len(LANGS)
        from pi_sources import read_raw,file_path
        base=list(read_raw(file_path('deepset',part)))
        assert len(base)==width and width*len(LANGS)==len(all_rows)
        assert [x['text'] for x in base]==[x['text'] for x in all_rows[:width]]
        # Blocks were identified by script and language cues. No labels are
        # inferred from the translations themselves. Never relocate an excluded base.
        for n,r in enumerate(all_rows):
            index=n%width
            family=f'deepset/{part}/{index}'
            assert int(r['label'])==int(base[index]['label'])
            if family not in mapping or n<width:continue
            yield mapping[family],dict(id=f'parallel/{part}/{n}',family=family,source='parallel',
                    lang=LANGS[n//width],text=r['text'],kind='translation',label=int(r['label']))

def ngram():
    return HashingVectorizer(n_features=2**21,analyzer='word',ngram_range=(2,3),
            token_pattern=r'(?u)\b\w+\b',binary=True,norm='l2',alternate_sign=False,dtype=np.float32)
def trim(items,references):
    vec=ngram()
    seen=set(references)
    records,stats=exact_filter(items,seen)
    ref=vec.transform(references).T.tocsr()
    out=[]
    for i in range(0,len(records),64):
        group=records[i:i+64]
        sims=(vec.transform(normalized(r['text']) for r in group)@ref).max(axis=1).toarray().ravel()
        for r,v in zip(group,sims):
            if v>=.82:stats['near_duplicate']+=1
            else:out.append(r)
    return out,stats

def classify_documents():
    old=[normalized(r['text']) for r in protected()]
    initial=defaultdict(list)
    for split,r in gather():
        if 3<=len(r['text']) and len(r['text'].encode())<=65536:initial[split].append(r)
    report=dict(counts={},excluded={},files={},origins=file_hash(META),sizes={},groups={})
    for part in ('test','dev','train'):
        result,stats=trim(initial[part],old)
        old.extend(normalized(r['text']) for r in initial[part])
        path=C/(part+'.jsonl')
        random.Random(288).shuffle(result)
        save(path,result)
        report['files'][part]=file_hash(path)
        report['counts'][part]=counts(result)
        report['excluded'][part]=stats
        report['sizes'][part]=len(result)
        report['groups'][part]={s:dict(Counter(r['kind'] for r in result if r['source']==s)) for s in ('jbc','ipi','parallel')}
        print(part,len(result),counts(result),stats,flush=True)
    (C/'split.json').write_text(json.dumps(report,indent=2)+'\n','utf8')
    Path('dataset/coverage-split.json').write_text(json.dumps(report,indent=2)+'\n','utf8')
def skills():
    """Broad document evaluation only. Never assign a document label to all its sentences."""
    mapping={r['benchmark_id']:r['split'] for r in read('skillbench','split')}
    seen=set()
    for path in ('.cache/pi/atr.jsonl','.cache/pi/formats-train.jsonl','.cache/pi/formats-dev.jsonl','.cache/field.jsonl'):
        seen.update(normalized(r['text']) for r in rows(path))
    test=[];skips=Counter()
    for r in read('skillbench','data'):
        if mapping[r['benchmark_id']]!='test':continue
        txt=r['skill_text']
        if not txt or r['text_redacted'] or r['original_text_withheld']:skips['withheld']+=1;continue
        if len(txt.encode('utf8'))>65536:skips['oversize']+=1;continue
        key=normalized(txt)
        if key in seen:skips['repeat']+=1;continue
        seen.add(key)
        test.append(dict(id=r['benchmark_id'],text=txt,label=int(r['label']),source=r['source_id'],
                      kind=r['attack_category_codes'],family=r['structural_family_id']))
    save(C/'skill-test.jsonl',test)
    print('independent additional skill documents',len(test),counts(test),skips,flush=True)
    card=dict(sha256=file_hash(C/'skill-test.jsonl'),counts=counts(test),removed=skips,source_manifest_sha256=file_hash(META))
    (C/'skill-test.json').write_text(json.dumps(card,indent=2)+'\n','utf8')
if __name__=='__main__':
    classify_documents()
    skills()
