"""Pin one local CTranslate2 data file, vocabulary and configuration. No model code."""
from pathlib import Path
import json,time,requests,hashlib
from pi_sources import file_hash
LOCAL=Path('.cache/mt')
REPO='Nextcloud-AI/madlad400-3b-mt-ct2-int8'
REV='aa32bbdeba7880eff2096ec044cb155a340a9400'
FILES={'spiece.model':(4427844,'ef11ac9a22c7503492f56d48dce53be20e339b63605983e9f27d2cd0e0f3922c'),
       'config.json':(224,None),'shared_vocabulary.json':(5477099,None),
       'model.bin':(2950208329,'77b9fd9ab97c1259d07089b5f854393dad81bc5fb5647d3f9a5d101c94f40daa')}
def acquire(name):
    size,hashval=FILES[name]
    out=LOCAL/name
    url=f'https://huggingface.co/{REPO}/resolve/{REV}/{name}'
    if not out.is_file():
        temp=out.with_suffix('.partial')
        for step in range(5):
            n=temp.stat().st_size if temp.exists() else 0
            if n==size:break
            try:
                with requests.get(url,timeout=(20,90),headers={'Range':f'bytes={n}-'} if n else {},stream=True) as resp:
                    if resp.status_code not in (200,206):raise ValueError((resp.status_code,name))
                    if resp.status_code==206:
                        if not resp.headers.get('Content-Range','').startswith(f'bytes {n}-'):raise ValueError('Unexpected range')
                    else:n=0
                    with temp.open('ab' if n else 'wb') as f:
                        for chunk in resp.iter_content(2**20):
                            f.write(chunk)
                            if f.tell()>size:raise ValueError('Size mismatch')
            except requests.RequestException as e:
                print('Transfer retry',name,type(e).__name__,flush=True)
                time.sleep(2**step)
        if temp.stat().st_size!=size or (hashval and file_hash(temp)!=hashval):raise ValueError(('Artifact mismatch',name))
        temp.replace(out)
    h=file_hash(out)
    if out.stat().st_size!=size or (hashval and h!=hashval):raise ValueError(name)
    print(name,size,h,flush=True)
    return h
if __name__=='__main__':
    LOCAL.mkdir(exist_ok=True,parents=True)
    meta=dict(repo=REPO,revision=REV,files={n:acquire(n) for n in FILES})
    file=Path('dataset/translation-source.json')
    if file.exists() and json.loads(file.read_text('utf8'))!=meta:raise ValueError('Changed artifact')
    file.write_text(json.dumps(meta,indent=2)+'\n','utf8')
