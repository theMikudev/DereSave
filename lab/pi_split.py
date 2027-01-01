"""Prevent overlap across defensive classification partitions, prior to model selection."""
import unicodedata, collections, copy
from pi_eval import *
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

def normalized(s):
    raw=unicodedata.normalize('NFKC',s.casefold())
    return ' '.join(re.findall(r'\w+',raw,re.UNICODE))

def sample_key(s):return int(digest('partition-902:'+s)[:12],16)%100
def exact_filter(data,forbidden):
    groups=collections.defaultdict(list)
    for x in data:groups[normalized(x['text'])].append(x)
    kept=[];n=collections.Counter()
    for txt,items_here in groups.items():
        if not txt:
            n['no_words']+=len(items_here)
        elif txt in forbidden:
            n['exact_overlap']+=len(items_here)
        elif len({x['label'] for x in items_here})>1:
            n['conflicts']+=len(items_here)
        else:
            kept.append(items_here[0])
            n['duplicates']+=len(items_here)-1
    return kept,n

def counts(items):
    return dict(collections.Counter(f"{x['source']}-{x['label']}" for x in items))

def materialize():
    dev=[];train=[];test=[]
    for name,(_,_,paths) in SOURCES.items():
        for split in paths:
            for x in items(name,split):
                if split=='test':
                    test.append(x)
                elif split=='validation' or (name!='shield' and sample_key(normalized(x['text']))<13):
                    dev.append(x)
                else:
                    train.append(x)
    test_texts={normalized(x['text']) for x in test}
    train_before,dev_before=counts(train),counts(dev)
    train,dt=exact_filter(train,test_texts|{normalized(x['text']) for x in dev})
    dev,dv=exact_filter(dev,test_texts)
    # Word bigram/trigram cosine for high lexical overlap. Labels and outcomes do not
    # inform which train or dev items are removed. A second exact check covers short texts.
    vec=HashingVectorizer(n_features=2**21,analyzer='word',ngram_range=(2,3),
            token_pattern=r'(?u)\b\w+\b',binary=True,norm='l2',alternate_sign=False,dtype=np.float32)
    print('near-duplicate audit',len(train),len(dev),len(test),flush=True)
    X=vec.transform(normalized(r['text']) for r in test+dev+train).tocsr()
    t=len(test);d=len(dev)
    def clean(start,stop,report,subset):
        kept=[]
        ref=X[:start].T.tocsr()
        for i in range(start,stop,128):
            sim=(X[i:min(i+128,stop)]@ref).max(axis=1).toarray().ravel()
            for j,value in enumerate(sim):
                if value>=.82:
                    report['near_overlap']+=1
                else:kept.append(subset[i+j-start])
        return kept
    dev=clean(t,t+d,dv,dev)
    train=clean(t+d,X.shape[0],dt,train)
    for name,data in [('train',train),('dev',dev),('test',test)]:
        save(ROOT/(name+'.jsonl'),data)
    report=dict(counts={'train':counts(train),'dev':counts(dev),'test':counts(test)},
                initial={'train':train_before,'dev':dev_before},removed={'train':dt,'dev':dv},
                sizes={'train':len(train),'dev':len(dev),'test':len(test)},
                normalized_test_texts=len(test_texts),threshold=.82,
                files={s:file_hash(ROOT/(s+'.jsonl')) for s in ('train','dev','test')})
    (ROOT/'split.json').write_text(json.dumps(report,indent=2),'utf8')
    print(report,flush=True)
if __name__=='__main__':materialize()
