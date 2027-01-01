"""Download pinned JSONL or Parquet only. Check byte sizes and content hashes before use."""
import json,requests,collections
from pathlib import Path
from pi_sources import file_hash
from core import rows

def static_data(SOURCES,C,MANIFEST):
    def target(source,filename):
        return C/(source+'-'+Path(filename).name)
    def stream(source,filename):
        path=target(source,filename)
        if path.suffix=='.parquet':
            import pyarrow.parquet as pq
            for b in pq.ParquetFile(path).iter_batches(batch_size=256,use_threads=False):yield from b.to_pylist()
        else:yield from rows(path)
    
    def fetch():
        C.mkdir(parents=True,exist_ok=True)
        metadata=json.loads(MANIFEST.read_text('utf8')) if MANIFEST.exists() else {}
        output={}
        for source,item in SOURCES.items():
            for filename,limit in item['files'].items():
                f=target(source,filename)
                if not f.exists():
                    tmp=f.with_suffix('.partial')
                    url='https://huggingface.co/datasets/{repo}/resolve/{revision}/'.format(**item)+filename
                    with requests.get(url,timeout=(20,125),stream=True) as resp:
                        if not resp.ok:raise OSError(f'Cannot retrieve {source}/{filename}: HTTP {resp.status_code}')
                        with tmp.open('wb') as out:
                            for chunk in resp.iter_content(2**19):
                                out.write(chunk)
                                if out.tell()>limit:raise ValueError('Input size')
                    if tmp.stat().st_size!=limit:raise ValueError('Partial download')
                    tmp.replace(f)
                if f.stat().st_size!=limit:raise ValueError('Input size')
                sha=file_hash(f)
                if f.name in metadata and metadata[f.name]['sha256']!=sha:raise ValueError('Input modified')
                fields=collections.Counter()
                n=0
                for record in stream(source,filename):
                    n+=1
                    fields.update({k:1 for k in record.keys()})
                record=dict(repo=item['repo'],revision=item['revision'],path=filename,sha256=sha,rows=n,size=limit,fields=fields)
                output[f.name]=record
                print(f.name,n,list(fields.keys()),flush=True)
        MANIFEST.write_text(json.dumps(output,indent=2)+'\n','utf8')
    def validated(source,filename):
        f=target(source,filename)
        record=json.loads(MANIFEST.read_text('utf8'))[f.name]
        if record['revision']!=SOURCES[source]['revision'] or record['sha256']!=file_hash(f):raise ValueError('Input changed')
        return stream(source,filename)
    
    return target,stream,fetch,validated
