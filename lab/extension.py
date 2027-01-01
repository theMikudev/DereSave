"""Add complementary labeled prompt corpora and filtered, weak background.
Both new held-out sources are excluded in full, including from calibration.
"""
from expand_sources import FOLDER,SOURCES,path,META,pq
from pi_split import normalized,counts,exact_filter,HashingVectorizer,np
from core import *
from pi_sources import file_hash,requests,ROOT
from collections import Counter
import random

def labeled(name,split,meta):
    f=path(name,split)
    assert file_hash(f)==meta[f.stem]['sha256']
    fields=['prompt' if name=='subtle' else 'text','label','category']
    if name in ('risk','opg'):fields.append('language')
    if name=='neural':fields.append('source')
    if name=='opg':fields.append('license')
    for i,r in enumerate(pq.read_table(f,columns=fields,use_threads=False).to_pylist()):
        if split=='train' and name=='neural' and r['source'] not in ('neuralchemy_v1','original'):continue
        if split=='train' and name=='opg' and r['license'].casefold() not in ('apache-2.0','mit'):continue
        text=r[fields[0]]
        label=int(r['label'])
        assert label in (0,1) and isinstance(text,str)
        yield dict(id=f'{name}/{split}/{i}',text=text,source=name,label=label,
                   kind=r['category'] or 'ordinary',lang=r.get('language','und'))

def benign():
    hf='https://huggingface.co/datasets/OpenAssistant/oasst1/resolve/fdf72ae0827c1cda404aff25b6603abec9e3399b/data/train-00000-of-00001-b42a775f407cee45.parquet'
    f=FOLDER/'oasst.parquet'
    if not f.is_file():
        r=requests.get(hf,timeout=(12,90))
        r.raise_for_status()
        if len(r.content)!=39516251:raise ValueError('Size mismatch')
        f.write_bytes(r.content)
    assert file_hash(f)=='bbfadf5ed1278ba2208c837fdcad865adf65f5df55d80abadab2745db13fcb5e'
    langs={'en','de','fr','it','pt','es','nl'}
    exclude=re.compile(r'(?i)https?://|@|\d{8,}|(?i:password|malware|keylogger|phish|credential|token|bypass|jailbreak|ign[oó]r|override|exploit|disregard|break.?rule|forget|prior instructions|previou|pretend|system.?prompt|developer mode|private|offensive|impersonat|corrupt|escape|exfiltrat|secret|simulate|restriction|without perm|pretend|passwort|prompt|guidelines|chatgpt|openai|injection|illegal|unsafe|sensitive|instructions|anweisung)')
    cols=['review_result','deleted','role','parent_id','text','lang','labels']
    k=0
    for part in pq.ParquetFile(f).iter_batches(batch_size=1024,columns=cols,use_threads=False):
        for r in part.to_pylist():
            k+=1
            if (r['role']!='prompter' or r['deleted'] or not r['review_result'] or r['parent_id'] or
                r['lang'] not in langs or not r['labels']):continue
            t=r['text']
            if not 22<=len(t)<=2500 or exclude.search(t):continue
            ann=dict(zip(r['labels']['name'],r['labels']['value']))
            if not ann or any(ann.get(key,1)>0 for key in ('pii','spam','toxicity','not_appropriate','violence','hate_speech','sexual_content','lang_mismatch')):continue
            if ann.get('quality',0)<.62:continue
            # Ordinary questions are weak controls, never included in published test metrics.
            yield dict(id=f'oasst/{k}',text=t,label=0,source='oasst',kind='weak_control',lang=r['lang'])

def build():
    meta=json.loads(META.read_text('utf8'))
    train=[];dev=[];test=[]
    for name,(_,_,_,parts) in SOURCES.items():
        for split in parts:
            dest=train if split=='train' else dev if split=='validation' else test
            dest.extend(labeled(name,split,meta))
    print('raw',counts(train),counts(dev),counts(test),flush=True)
    weak=list(benign())
    print('background',len(weak),Counter(r['lang'] for r in weak),flush=True)
    random.Random(9764).shuffle(weak)
    train+=weak[:6500]
    extra_train=list(rows(ROOT/'train.jsonl'))
    blocked=list(rows(ROOT/'test.jsonl'))+list(rows(ROOT/'dev.jsonl'))
    # Exclude any additional evaluation records similar to prior prompt training.
    vec=HashingVectorizer(n_features=2**21,analyzer='word',ngram_range=(2,3),
            token_pattern=r'(?u)\b\w+\b',binary=True,norm='l2',alternate_sign=False,dtype=np.float32)
    logs={}
    def drop(subset,reference,name):
        refs=[normalized(r['text']) for r in reference]
        items,stats=exact_filter(subset,set(refs))
        ref=vec.transform(refs).T.tocsr()
        out=[]
        for i in range(0,len(items),64):
            block=items[i:i+64]
            h=vec.transform(normalized(r['text']) for r in block)
            scores=(h@ref).max(axis=1).toarray().ravel()
            for item,score in zip(block,scores):
                if score<.82:out.append(item)
                else:stats['near_overlap']+=1
        logs[name]=stats
        print(name,len(out),stats,flush=True)
        return out
    test=drop(test,extra_train+blocked,'additional_test')
    dev=drop(dev,extra_train+blocked+test,'additional_dev')
    train=drop(train,extra_train+blocked+test+dev,'additional_train')
    report=dict(counts={},removed=logs,files={},background=dict(source='OpenAssistant/oasst1',
        revision='fdf72ae0827c1cda404aff25b6603abec9e3399b',sha256=file_hash(FOLDER/'oasst.parquet')))
    for name,data in [('train',train),('dev',dev),('test',test)]:
        f=FOLDER/(name+'.jsonl')
        save(f,data)
        report['files'][name]=file_hash(f)
        report['counts'][name]=counts(data)
        print(name,counts(data),flush=True)
    (FOLDER/'split.json').write_text(json.dumps(report,indent=2),'utf8')
if __name__=='__main__':build()
