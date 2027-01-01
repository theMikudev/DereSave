"""Download pinned classification data only. Log column names and aggregate categories.
Untrusted skill text is never written to an execution or instruction directory.
"""
from pathlib import Path
import collections,csv,json,re,requests,os
from concurrent.futures import ThreadPoolExecutor
from pi_sources import file_hash,read_raw
import pyarrow.parquet as pq

C=Path('.cache/coverage')
META=Path('dataset/coverage-sources.json')
SOURCES={
    'ipi':('Tamarillo/agent-injection-spans-2026','ec9ec02e0126691bd555954a8ee2ba8ead9e6da8',{'all':'data/train.jsonl'}),
    'jbc':('jackhhao/jailbreak-classification','2f2ceeb39658696fd3f462403562b6eea5306287',{s:f'default/jailbreak_dataset_{s}.csv' for s in ('train','test')}),
    'parallel':('rikka-snow/prompt-injection-multilingual','f1ad1f3dd44581f53a4c67e96a9dde2fb419ee5b',{s:f'data/{s}-00000-of-00001.parquet' for s in ('train','test')}),
    'skillbench':('ProtectSkills/MaliciousSkillBench','d4b42ce5766a6e0359c987cf59c1007cb3795a90',
        {'data':'primary.parquet','split':'splits/source_disjoint.parquet','metadata':'metadata.parquet'}),
}
def local(key,part):
    return C/(key+'-'+part+Path(SOURCES[key][2][part]).suffix)
def read(key,part,fields=None,verify=True):
    path=local(key,part)
    if verify and file_hash(path)!=json.loads(META.read_text('utf8'))[path.stem]['sha256']:raise ValueError('Input changed')
    if path.suffix=='.parquet':
        for batch in pq.ParquetFile(path).iter_batches(batch_size=512,columns=fields,use_threads=False):
            yield from batch.to_pylist()
    else:
        csv.field_size_limit(1024*1024)
        yield from read_raw(path)
def get(item):
    key,part=item
    repo,commit,paths=SOURCES[key]
    dest=local(key,part)
    if not dest.exists():
        url=f'https://huggingface.co/datasets/{repo}/resolve/{commit}/{paths[part]}'
        with requests.get(url,timeout=(15,100),stream=True) as resp:
            if resp.status_code!=200:raise ValueError((key,part,resp.status_code))
            tmp=dest.with_suffix(dest.suffix+'.tmp')
            with tmp.open('wb') as f:
                for chunk in resp.iter_content(2**19):
                    f.write(chunk)
                    if f.tell()>80*2**20:raise ValueError('Size limit exceeded')
        tmp.replace(dest)
    sha=file_hash(dest)
    if META.is_file():
        old=json.loads(META.read_text('utf8')).get(dest.stem)
        if old and sha!=old['sha256']:raise ValueError('Unexpected data')
    summary=collections.defaultdict(collections.Counter)
    count=0
    for r in read(key,part,verify=False):
        count+=1
        if count==1:cols=list(r)
        for k in ('label','label_id','language','lang','source','category','subset','split','type','is_jailbreak','jailbreak','verdict'):
            if k not in r:continue
            val=str(r[k])
            if re.fullmatch(r'[\w= ._/-]{1,48}',val):summary[k][val]+=1
    print(key,part,count,cols,{k:v.most_common(16) for k,v in summary.items()},flush=True)
    return dict(repo=repo,revision=commit,file=paths[part],sha256=sha,rows=count)
if __name__=='__main__':
    C.mkdir(parents=True,exist_ok=True)
    specs=[(k,p) for k,(_,_,paths) in SOURCES.items() for p in paths]
    with ThreadPoolExecutor(4) as executor:
        out=dict(zip([local(*a).stem for a in specs],executor.map(get,specs)))
    META.write_text(json.dumps(out,indent=2)+'\n','utf8')
