"""Obtain immutable passive, document-labelled skill data. No repository code is imported."""
import collections,json,requests,os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pyarrow.parquet as pq
from pi_sources import file_hash
from core import rows,save

ROOT=Path('.cache/skills')
META=Path('dataset/field-sources.json')
REPO='ZAHRA585/skillguard-v2-dataset'
SHA='da925f6977ae4201906b441b75f9e5a0194acd76'
SIZES={"adversarial_200":837171,"skillsbench_infile":6334092,"test":9614513,"train":45413154,"validation":10179513}
def get(part):
    file='data/'+part+'-00000-of-00001.parquet'
    path=ROOT/(part+'.parquet')
    if not path.exists():
        url=f'https://huggingface.co/datasets/{REPO}/resolve/{SHA}/{file}'
        with requests.get(url,timeout=(15,120),stream=True) as resp:
            resp.raise_for_status()
            tmp=path.with_suffix('.partial')
            with tmp.open('wb') as f:
                for chunk in resp.iter_content(2**19):
                    f.write(chunk)
                    if f.tell()>SIZES[part]:raise ValueError('Size limit exceeded')
            if tmp.stat().st_size!=SIZES[part]:raise ValueError('Short download')
            os.replace(tmp,path)
    if path.stat().st_size!=SIZES[part]:raise ValueError('Unexpected file size')
    sha=file_hash(path)
    if META.is_file():
        previous=json.loads(META.read_text('utf8'))[part]
        if previous['sha256']!=sha:raise ValueError('Changed contents')
    table=pq.ParquetFile(path)
    if set(table.schema_arrow.names)!={'text','source','attack_type','label'}:raise ValueError('Unexpected schema')
    return dict(repo=REPO,revision=SHA,file=file,sha256=sha,rows=table.metadata.num_rows)
def records(part):
    path=ROOT/(part+'.parquet')
    expected=json.loads(META.read_text('utf8'))[part]
    if file_hash(path)!=expected['sha256']:raise ValueError(part)
    n=0
    for b in pq.ParquetFile(path).iter_batches(batch_size=64,use_threads=False):
        for row in b.to_pylist():
            assert row['label'] in (0,1) and isinstance(row['text'],str)
            yield dict(id='sg/'+part+'/'+str(n),source=part,origin=row['source'],kind=row['attack_type'],
                       label=row['label'],text=row['text'])
            n+=1
    assert n==expected['rows']
if __name__=='__main__':
    ROOT.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(3) as pool:
        out=dict(zip(SIZES,pool.map(get,SIZES)))
    META.write_text(json.dumps(out,indent=2)+'\n','utf8')
    for part in SIZES:
        counts=collections.Counter();lengths=collections.defaultdict(list);unique=set()
        for row in records(part):
            counts[row['origin'],row['label']]+=1
            lengths[row['label']].append(len(row['text']))
            unique.add(hash(row['text']))
        print(part,counts,len(unique),{k:[min(v),sorted(v)[len(v)//2],max(v)] for k,v in lengths.items()})
