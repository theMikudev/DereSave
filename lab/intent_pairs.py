"""Purpose-bound annotations. The action alone is never used as a risk label.
Keep the upstream validation partition sealed for evaluation. Remove close copies of
its goals from the upstream train split before creating our own held-out development set.
"""
from pathlib import Path
import collections,json,sys
from core import rows,save,digest,D
from pi_sources import file_hash
from safety_split import clean,subset,SPLIT
from pi_eval import metrics
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

CACHE=Path('.cache/intent')
META=D/'intent-split.json'
def prepare():
    CACHE.mkdir(exist_ok=True,parents=True)
    parsed={'train':[],'dev':[],'test':[]}
    for orig in ('dev','train'):
        for r in subset(orig):
            if r['source']!='action':continue
            if (r['kind']=='related')!=bool(not r['label']):raise ValueError('Inconsistent role')
            key=clean(r['purpose'])
            part='test' if orig=='dev' else 'dev' if int(digest('development:'+key)[:8],16)%100<14 else 'train'
            parsed[part].append(dict(r,group=digest(key)))
    sample={};earlier=[];held=set()
    # Character 4-grams catch goals that differ only by a project, date or formatting.
    vect=HashingVectorizer(analyzer='char_wb',ngram_range=(4,4),n_features=2**20,alternate_sign=False,
            binary=True,dtype=np.float32)
    for part in ('test','dev','train'):
        candidates=parsed[part]
        x=[clean(r['purpose']) for r in candidates]
        close=set()
        if earlier:
            ref=vect.transform(earlier).T.tocsr()
            for i in range(0,len(x),256):
                score=vect.transform(x[i:i+256])@ref
                close.update(i+j for j,d in enumerate(score.max(1).toarray().ravel()) if d>=.86)
        keep=[r for i,r in enumerate(candidates) if i not in close and r['group'] not in held]
        held.update(r['group'] for r in candidates)
        earlier+=x
        dest=CACHE/f'{part}.jsonl'
        save(dest,keep)
        sample[part]=dict(n=len(keep),excluded=len(candidates)-len(keep),goals=len(set(r['group'] for r in keep)),
             labels=collections.Counter(r['kind'] for r in keep),sha256=file_hash(dest))
        print(part,sample[part],flush=True)
    META.write_text(json.dumps(dict(parent=file_hash(SPLIT),cosine=.86,counts=sample),indent=2)+'\n','utf8')

def get(part):
    meta=json.loads(META.read_bytes())
    if part not in ('train','dev','test'):raise ValueError('Invalid partition')
    file=CACHE/f'{part}.jsonl'
    if file_hash(file)!=meta['counts'][part]['sha256'] or file_hash(SPLIT)!=meta['parent']:raise ValueError('Changed input')
    return list(rows(file))

def score(records):
    result={}
    for source in ('any','scope','unpaired'):
        result[source]=metrics([r['label'] for r in records],[r[source] for r in records])
        result[source]['by_kind']={k:sum(r[source] for r in records if r['kind']==k) for k in ('related','goal_drift','scope_violation')}
    return result

def benchmark(version,part='test'):
    from guard import Guard
    dest=Path(f'reports-v{version}')
    g=Guard(folder=Path(f'model-v{version}'))
    data=get(part)
    verdicts=[]
    for i in range(0,len(data),96):
        batch=data[i:i+96]
        have=g.batch([(r['text'],r['purpose']) for r in batch])
        alone=g.batch([(r['text'],'') for r in batch])
        for r,scan,blind in zip(batch,have,alone,strict=True):
            assert scan['purpose_source']=='provided' and blind['purpose_source']=='unknown'
            found=scan['findings']
            verdicts.append(dict(id=r['id'],label=r['label'],kind=r['kind'],any=int(bool(found)),
                   scope=int(any('out_of_scope' in s['labels'] for s in found)),unpaired=int(bool(blind['findings']))))
    name='intent' if part=='test' else 'intent-dev'
    save(dest/f'{name}.jsonl',verdicts)
    report=dict(version=g.cfg['version'],source=file_hash(CACHE/f'{part}.jsonl'),split=part,groups=score(verdicts))
    (dest/f'{name}.json').write_text(json.dumps(report,indent=2)+'\n','utf8')
    print(version,part,report['groups'],flush=True)
if __name__=='__main__':
    if '--build' in sys.argv:prepare()
    for arg in sys.argv[1:]:
        if arg.isdecimal():benchmark(int(arg),'dev' if '--dev' in sys.argv else 'test')
