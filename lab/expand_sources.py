"""Pin additional text-only defensive examples, then report schema and label counts.
New source-level evaluation groups never participate in optimization.
"""
from pi_sources import file_hash,requests,collections,Path,json,ThreadPoolExecutor
import pyarrow.parquet as pq
FOLDER=Path('.cache/extend')
META=Path('dataset/extension-sources.json')
SOURCES={
 'opg':('bx33661/open-prompt-guard','68384897b63f4eb6916ae393a7cee3fc33b519fe','data/',('train','validation','test','test_hard')),
 'neural':('neuralchemy/Prompt-injection-dataset','7d70432dfcf47a821612cbf9d34e9d9e3ad20e75','core/',('train','validation','test')),
 'subtle':('wambosec/prompt-injections-subtle','cd789a6e362aa72624d7f835c5270c8c3bdaf524','data/',('test',)),
 'risk':('gcjordi/CiberIA-PromptRisk-v1','d25fd20437a757cd47a473d9139947d9de227323','data/',('test',)),
}
def path(name,split):return FOLDER/(name+'-'+split+'.parquet')
def acquire(spec):
    source,split=spec
    repo,revision,prefix,_=SOURCES[source]
    remote=prefix+split+'-00000-of-00001.parquet'
    dest=path(source,split)
    if not dest.exists():
        r=requests.get(f'https://huggingface.co/datasets/{repo}/resolve/{revision}/{remote}',timeout=(12,85))
        r.raise_for_status()
        if not 50<len(r.content)<12_000_000 or r.content[:4]!=b'PAR1':raise ValueError('Unexpected data')
        dest.write_bytes(r.content)
    digest=file_hash(dest)
    old=json.loads(META.read_text('utf8')) if META.exists() else {}
    if dest.stem in old and old[dest.stem]['sha256']!=digest:raise ValueError('Resource changed')
    f=pq.ParquetFile(dest)
    fields=f.schema_arrow.names
    summary={}
    for col in ('label','language','source','data_source','is_injection','category','type'):
        if col in fields:
            counts=collections.Counter(str(v) for v in f.read(columns=[col],use_threads=False).column(0).to_pylist())
            summary[col]=[(v,n) for v,n in counts.most_common(5) if len(v)<40 and '\n' not in v]
    if split in ('test','train'):print(source,split,f.metadata.num_rows,fields,summary,flush=True)
    return dict(repo=repo,revision=revision,file=remote,sha256=digest,rows=f.metadata.num_rows)
if __name__=='__main__':
    FOLDER.mkdir(exist_ok=True,parents=True)
    args=[(k,split) for k,(_,_,_,parts) in SOURCES.items() for split in parts]
    with ThreadPoolExecutor(4) as executor:
        records=dict(zip([path(*a).stem for a in args],executor.map(acquire,args)))
    META.write_text(json.dumps(records,indent=2)+'\n','utf8')
