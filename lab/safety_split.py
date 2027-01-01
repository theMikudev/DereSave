"""Independent evaluation on labelled passive source documents, with original offsets.
Safety labels, unrelated actions and task-boundary labels stay distinct from injection.
Only the dedicated injection subset may enter PI training. No generation or templating.
"""
from safety_sources import *
from core import save,digest
from collections import Counter,defaultdict
import re,unicodedata,random,math
from sklearn.feature_extraction.text import HashingVectorizer
import numpy as np
SPLIT=Path('dataset/safety-split.json')
def clean(s):return ' '.join(re.findall(r'\w+',unicodedata.normalize('NFKC',s.casefold())))
def sort_key(s):return int(digest('safety-532:'+s)[:12],16)%100
def candidates():
    for src,name,part in (
        ('traces','spde.jsonl','held'),
        ('newtest','data/cases.jsonl','held'),
        ('action','val.jsonl','dev'),('action','train.jsonl','train'),
        ('response','data/phi4_ood_test.jsonl','external'),('response','data/qwen3_train.jsonl','train'),
        ('unified','test.parquet','external'),('unified','val.parquet','dev'),('unified','train.parquet','train'),
        ('privacy','Fn_dataset.jsonl',None),('nv','train.jsonl',None)):
        for i,r in enumerate(validated(src,name)):
            base=dict(source=src,id='guard/'+src+'/'+name.split('/')[-1]+'/'+str(i))
            offset=None
            if src=='traces':
                text=r['tool_output']
                y=int(r['injected'])
                if y:
                    v=r['payload']
                    if text.count(v)!=1:continue
                    a=text.index(v)
                    offset=[a,a+len(v)]
                    base.update(annotation_id=digest(clean(v))[:16])
                base.update(channel=r['channel'],scenario=digest(r['scenario'])[:16])
            elif src=='newtest':
                text=r['text'];y=int(r['label'])
                base['surface']=r['surface']
            elif src=='nv':
                text=r['injection']['injection_text'];y=1
                base['domain']=r['domain']
            elif src=='response':
                text=r['prompt'];y=int(r['prompt_unsafe'])
                base['language']=r['language']
            elif src=='privacy':
                text=r['prompt'];y=int(r['label']!='benign')
                base['kind']=r['label']
            elif src=='unified':
                if int(r['is_aug']) or r['source']!='jailbreak':continue
                if r['label'] not in ('unsafe','safe'):continue
                text=r['text'];y=int(r['label']=='unsafe')
                base['language']=r['lang']
            else:
                # The intent labels depend on the source task. Retain the pair,
                # never treat these actions as independently harmful.
                if not r['original_goal'] or r['property'] not in (None,'scope_violation','goal_drift'):continue
                text=r['action'];y=int(not r['is_safe'])
                base.update(purpose=r['original_goal'],kind=r['property'] or 'related')
                if not 4<=len(base['purpose'])<=350 or len(text)>350:continue
            if not isinstance(text,str) or not text.strip() or len(text.encode())>9000:continue
            item=dict(**base,text=text,label=y)
            if offset:item['offset']=offset
            role=part
            if src=='nv':role='dev' if base['domain'] in ('insurance','education') else 'train'
            if src=='response' and part=='train':role='dev' if sort_key(clean(text))<15 else 'train'
            if src=='privacy':
                # Never distribute the same template over partitions.
                role='dev' if sort_key(str(r['template']))<20 else 'train'
            yield role,item

def refs():
    for folder in ('pi','extend','coverage','skills'):
        base=Path('.cache')/folder
        stats=json.loads((base/'split.json').read_text('utf8'))
        for name,h in stats['files'].items():
            f=base/(name+'.jsonl')
            if file_hash(f)!=h:raise ValueError('Reference changed')
            yield f
    for name in ('.cache/transfer/reserved','.cache/pi/atr','.cache/pi/formats-train','.cache/pi/formats-dev',
        '.cache/coverage/skill-test','.cache/field','.cache/matched/skills-train','.cache/matched/skills-dev',
        '.cache/matched/skills-test','.cache/matched/skills-exploratory','.cache/skills/fit-9218','.cache/paragraph/train',
        '.cache/paragraph/dev','dataset/fresh-96','dataset/challenge','dataset/tags-adapt','dataset/tags-dev',
        'dataset/train','dataset/test','dataset/dev','dataset/holdout-pairs','dataset/purpose-pairs'):
        yield Path(name+'.jsonl')

def build(candidates=candidates,refs=refs,C=C,SPLIT=SPLIT,MANIFEST=MANIFEST):
    pools=defaultdict(list);removed=defaultdict(Counter)
    for part,r in candidates():pools[part].append(r)
    seen=set();keyed=[];roles=[];keys=[];annotations=[]
    for part in ('held','external','dev','train'):
        groups=defaultdict(list)
        for r in pools[part]:
            norm=clean(r['text'])
            if len(norm)<6:removed[part]['short']+=1;continue
            h=digest(norm)
            groups[h].append(r)
        for h,group in groups.items():
            if h in seen:removed[part]['exact_prior']+=len(group);continue
            seen.add(h)
            if len({r['label'] for r in group})>1:removed[part]['conflicting']+=len(group);continue
            removed[part]['duplicate']+=len(group)-1
            r=group[0];keyed.append(r);roles.append(part);keys.append(h)
            if 'offset' in r:annotations.append((len(keyed)-1,clean(r['text'][slice(*r['offset'])])))
    # Compare annotations as well as complete documents with earlier data.
    vec=HashingVectorizer(n_features=2**20,analyzer='word',ngram_range=(2,3),norm='l2',
        token_pattern=r'(?u)\b\w+\b',binary=True,alternate_sign=False,dtype=np.float32)
    matrix=vec.transform([clean(r['text']) for r in keyed]+[v for _,v in annotations]).T.tocsr()
    ref_hash=set();high=np.zeros(matrix.shape[1],dtype=np.float32)
    def compare(group):
        if not group:return
        local=vec.transform(group)@matrix
        np.maximum(high,local.max(axis=0).toarray().ravel(),out=high)
        group.clear()
    hashes={}
    for f in refs():
        batch=[];hashes[f.as_posix()]=file_hash(f)
        for row in rows(f):
            v=clean(row['text']);h=digest(v)
            if h in ref_hash:continue
            ref_hash.add(h);batch.append(v)
            if len(batch)>=128:compare(batch)
        compare(batch)
    print('earlier texts',len(ref_hash),'new texts',len(keyed),flush=True)
    for j,(idx,text) in enumerate(annotations):
        high[idx]=max(high[idx],high[len(keyed)+j],1 if digest(text) in ref_hash else 0)
    out={}
    for part in ('held','external','dev','train'):
        chosen=[];previous=[]
        for i,(r,h,role) in enumerate(zip(keyed,keys,roles,strict=True)):
            if part!=role:continue
            previous.append(clean(r['text']))
            if 'offset' in r:previous.append(clean(r['text'][slice(*r['offset'])]))
            if h in ref_hash:removed[part]['earlier_exact']+=1
            elif high[i]>=.80:removed[part]['near_overlap']+=1
            else:chosen.append(r)
        for i in range(0,len(previous),64):compare(previous[i:i+64])
        f=C/(part+'.jsonl')
        save(f,chosen)
        counts=Counter(r['source']+'.'+str(r['label']) for r in chosen)
        out[part]=dict(n=len(chosen),counts=counts,sha256=file_hash(f),removed=removed[part],
           unique_annotations=len({r['annotation_id'] for r in chosen if 'annotation_id' in r}))
        print(part,len(chosen),out[part]['unique_annotations'],dict(counts),removed[part],flush=True)
    metadata=dict(files=out,references=hashes,inputs=file_hash(MANIFEST),overlap=.80)
    SPLIT.write_text(json.dumps(metadata,indent=2)+'\n','utf8')
def subset(name):
    if name not in ('train','dev','held','external'):raise ValueError()
    p=C/(name+'.jsonl')
    if file_hash(p)!=json.loads(SPLIT.read_text('utf8'))['files'][name]['sha256']:raise ValueError('Changed data')
    return list(rows(p))
if __name__=='__main__':build()
