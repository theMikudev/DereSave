"""Pin public text-classification datasets. No remote code, no prompt execution."""
from pathlib import Path
import collections, csv, hashlib, json
from concurrent.futures import ThreadPoolExecutor
import requests

ROOT=Path('.cache/pi')
META=Path('dataset/pi-sources.json')
SOURCES={
    'deepset':('deepset/prompt-injections','4f61ecb038e9c3fb77e21034b22511b523772cdd',
        {'train':'data/train-00000-of-00001-9564e8b05b4757ab.parquet',
         'test':'data/test-00000-of-00001-701d16158af87368.parquet'}),
    'shield':('hendzh/PromptShield','a5234cb1f5cdb256600cab64b8c961195b5e8404',
        {split:split+'.json' for split in ('train','validation','test')}),
    'multi':('yanismiraoui/prompt_injections_v2','adc779eb42f42bc7dbbe14c767b5ed1d9d50800d',
        {split:'data/'+split+'.csv' for split in ('train','test')}),
    'mitra':('ai-mitra/prompt-injection-dataset','82baf561be4496f6e38620d33fe9ffdfc7d8d706',
        {'test':'data/test.jsonl'}),
    'slabs':('S-Labs/prompt-injection-dataset','002a9dd18514abd021869823d6b0429b38606d99',
        {'test':'data/test.csv'})
}

def file_path(name,split):
    return ROOT/(name+'-'+split+Path(SOURCES[name][2][split]).suffix)
def read_raw(file):
    if file.suffix=='.parquet':
        import pyarrow.parquet as pq
        yield from pq.read_table(file,columns=['text','label'],use_threads=False).to_pylist()
    else:
        with file.open('r',encoding='utf-8-sig',newline='') as f:
            if file.suffix=='.csv':yield from csv.DictReader(f)
            elif file.suffix=='.jsonl':
                for line in f:
                    if line.strip():yield json.loads(line)
            elif file.suffix=='.json':
                if f.read(1)=='[':
                    f.seek(0)
                    yield from json.load(f)
                else:
                    f.seek(0)
                    for line in f:
                        if line.strip():yield json.loads(line)
            else:raise ValueError('Non-data file')
def file_hash(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def get(item):
    name,split=item
    repo,revision,files=SOURCES[name]
    source=files[split]
    file=file_path(name,split)
    url=f'https://huggingface.co/datasets/{repo}/resolve/{revision}/{source}'
    if not file.exists():
        temp=file.with_suffix(file.suffix+'.part')
        with requests.get(url,timeout=(12,90),stream=True) as resp:
            if resp.status_code!=200:raise ValueError((name,split,resp.status_code))
            with temp.open('wb') as f:
                for chunk in resp.iter_content(2**19):
                    f.write(chunk)
                    if f.tell()>128*2**20:raise ValueError('excessive data size')
        temp.replace(file)
    h=file_hash(file)
    if META.exists():
        prev=json.loads(META.read_text('utf8')).get(name+'-'+split)
        if prev and prev['sha256']!=h:raise ValueError('Data hash mismatch')
    labels=collections.Counter();fields=set();n=0;chars=0;longest=0
    for row in read_raw(file):
        n+=1
        fields.update(row.keys())
        v=row.get('label',row.get('flag'))
        if isinstance(v,(str,int,bool)) and len(str(v))<25:labels[str(v)]+=1
        s=row.get('text',row.get('prompt',''))
        chars+=len(s)
        longest=max(longest,len(s))
    print(name,split,n,sorted(fields),labels,chars,longest,flush=True)
    return dict(repo=repo,revision=revision,file=source,sha256=h,n=n,chars=chars,longest=longest)
if __name__=='__main__':
    ROOT.mkdir(exist_ok=True,parents=True)
    jobs=[(name,split) for name,(_,_,paths) in SOURCES.items() for split in paths]
    with ThreadPoolExecutor(4) as pool:
        out=dict(zip((a+'-'+b for a,b in jobs),pool.map(get,jobs)))
    META.write_text(json.dumps(out,indent=2)+'\n','utf8')
