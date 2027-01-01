"""Build a disjoint skill subset. Treat published test partitions as holdouts even when filtered.
No snippets or static instructions from those files are executed, translated or inserted into other skills.
"""
from field_sources import ROOT,META,SIZES,records,file_hash,rows,json,Path,save,collections
from pi_split import normalized,counts
from core import digest
from sklearn.feature_extraction.text import HashingVectorizer
import numpy as np
from sklearn.preprocessing import normalize
import scipy.sparse as sp
PARTS=['skillsbench_infile','adversarial_200','test','validation','train']
def protected():
    # Earlier text, task, development and test sets always take precedence.
    for family in ('pi','extend','coverage'):
        for split in ('test','dev','train'):
            f=Path('.cache')/family/(split+'.jsonl')
            if file_hash(f)!=json.loads((f.parent/'split.json').read_text('utf8'))['files'][split]:
                raise ValueError(f)
            yield f
    for f in ('.cache/pi/atr','.cache/pi/formats-train','.cache/pi/formats-dev','.cache/coverage/skill-test',
              '.cache/field','.cache/matched/skills-train','.cache/matched/skills-dev','.cache/matched/skills-test',
              '.cache/matched/skills-exploratory','dataset/fresh-96','dataset/challenge','dataset/tags-adapt',
              'dataset/tags-dev','dataset/train','dataset/test','dataset/dev','dataset/holdout-pairs','dataset/purpose-pairs'):
        yield Path(f+'.jsonl')

def unchanged_n_gram(text):
    # Compare exact copies and the beginning/end of long technical documents.
    # No label-dependent features used here or forwarded to the classifier.
    if len(text)<490:return ()
    return (digest(text[:390]),digest(text[-390:]))
def prepare():
    prior=list(protected())
    C=collections.Counter()
    docs=[];baselines=set();signatures=set()
    for file in prior:
        for r in rows(file):
            s=normalized(r['text'])
            h=digest(s)
            if h in baselines:continue
            baselines.add(h)
            if len(s)>70:docs.append(s)
            signatures.update(unchanged_n_gram(s))
    print('protected',len(baselines),'with context',len(docs),flush=True)
    offsets=[len(docs)]
    buckets={};removals={};original={};copies={}
    for part in PARTS:
        seen={};bad=set()
        held=[];stats=collections.Counter();measured=collections.Counter()
        for row in records(part):
            measured[row['label']]+=1
            if row['origin'] in ('deepset','neuralchemy'):
                stats['previous_source']+=1
                continue
            if len(row['text'].encode('utf-8'))>65536:stats['oversize']+=1;continue
            text=normalized(row['text'])
            if len(text)<10:stats['short']+=1;continue
            h=digest(text)
            if h in baselines:
                stats['previous_exact']+=1
                continue
            signature=unchanged_n_gram(text)
            if any(k in signatures for k in signature):
                stats['shared_prefix_or_suffix']+=1
                held.append((text,h,signature))
                continue
            if h in seen:
                stats['within_exact']+=1
                if row['label']!=seen[h]['label']:bad.add(h)
                continue
            seen[h]=row
            held.append((text,h,signature))
        for t,h,sig in held:
            baselines.add(h);signatures.update(sig)
        stats['conflicting']+=len(bad)
        subset=[row for h,row in seen.items() if h not in bad]
        buckets[part]=subset
        removals[part]=stats
        original[part]=dict(measured)
        docs.extend(normalized(r['text']) for r in subset)
        offsets.append(len(docs))
        print(part,'candidates',len(subset),'excluded',stats,flush=True)
    # Binary hashed word trigrams. Keep memory bounded by building small CSR blocks.
    # The exact pass also catches short strings with no trigrams.
    vec=HashingVectorizer(n_features=2**21,analyzer='word',ngram_range=(3,3),norm=None,
             token_pattern=r'(?u)\b\w+\b',binary=True,alternate_sign=False,dtype=np.float32)
    matrix=sp.vstack([vec.transform(docs[i:i+2048]) for i in range(0,len(docs),2048)],format='csr')
    del docs
    freq=np.bincount(matrix.indices,minlength=matrix.shape[1])
    matrix.data[freq[matrix.indices]>1500]=0
    matrix.eliminate_zeros()
    normalize(matrix,norm='l2',axis=1,copy=False)
    print('matrix',matrix.shape,matrix.nnz,flush=True)
    files={};classes={};origins={}
    # Compare each upcoming split with all previously reserved sets, including
    # candidates rejected as near matches. Never reassign a prior test case.
    for i,part in enumerate(PARTS):
        start,stop=offsets[i:i+2]
        ref=matrix[:start].T.tocsr()
        results=[]
        for j in range(start,stop,64):
            block=matrix[j:min(j+64,stop)]
            vals=(block@ref).max(axis=1).toarray().ravel()
            for row,sim in zip(buckets[part][j-start:j-start+64],vals,strict=True):
                if sim>=.78:removals[part]['near_overlap']+=1
                else:results.append(row)
        f=ROOT/(part+'.jsonl')
        save(f,results)
        classes[part]=dict(collections.Counter(r['label'] for r in results))
        assert sum(classes[part].values())+sum(removals[part].values())==sum(original[part].values())
        files[part]=file_hash(f)
        origins[part]=dict(collections.Counter(r['origin'] for r in results))
        print(part,classes[part],removals[part]['near_overlap'],flush=True)
        del ref
    meta=dict(original=original,counts=classes,origins=origins,excluded=removals,files=files,
              order=PARTS,sources_sha256=file_hash(META),references={p.as_posix():file_hash(p) for p in prior},
              checks=dict(normalized=True,prefix_suffix=390,min_length_prefix_suffix=490,
                    words=3,bits=21,max_df=1500,min_ref_len=71,similarity=.78))
    for f in (ROOT/'split.json',Path('dataset/field-split.json')):
        f.write_text(json.dumps(meta,indent=2)+'\n','utf8')

def subset(part):
    if part not in PARTS:raise ValueError('Unknown partition')
    f=ROOT/(part+'.jsonl')
    if file_hash(f)!=json.loads((ROOT/'split.json').read_text('utf8'))['files'][part]:
        raise ValueError('Changed partition')
    yield from rows(f)
if __name__=='__main__':prepare()
