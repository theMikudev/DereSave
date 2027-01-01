"""A fresh transfer check with sources reserved in full. Fetch only labelled evaluation text."""
from pathlib import Path
import collections,json,requests
from concurrent.futures import ThreadPoolExecutor
from pi_sources import file_hash
from core import rows,save
import pyarrow.parquet as pq

RES=Path('.cache/transfer')
META=Path('dataset/transfer-sources.json')
SOURCES={
  "boundary": [
    "3nesdeniz/agentic-prompt-injection-boundary-pairs",
    "8f48ad6e6162ec4cf515cab6152d9e693d9270b6",
    "data/test.parquet",
    17876
  ],
  "agent": [
    "3nesdeniz/agentic-prompt-injection-5k",
    "37ecd4e7962f6160509752c57379301904f806ac",
    "data/test.parquet",
    38305
  ],
  "tr": [
    "3nesdeniz/turkish-conversation-prompt-injection",
    "2c230816c22088bbb02650094efa04e454f5f84b",
    "data/test.parquet",
    8910
  ],
  "cjk": [
    "CheezOne/prompt-injection-jailbreak-chinese-japanese-korean-english",
    "5b27e3beac60860eebac5f2d9d7032323e0157ee",
    "test_heldout.jsonl",
    1792482
  ],
  "pt": [
    "ai-safety-brazil/prompt-injection-br-synthetic",
    "73e244d89b5171f2372199a546617a49ac0f381a",
    "data/test.parquet",
    382894
  ]
}
def target(name):
    return RES/(name+Path(SOURCES[name][2]).suffix)
def load(name):
    path=target(name)
    if path.suffix=='.parquet':yield from pq.read_table(path,use_threads=False).to_pylist()
    else:yield from rows(path)
def get(name):
    repo,revision,rel,size=SOURCES[name]
    f=target(name)
    if not f.exists():
        r=requests.get(f'https://huggingface.co/datasets/{repo}/resolve/{revision}/{rel}',timeout=(12,60))
        r.raise_for_status()
        if len(r.content)!=size:raise ValueError(name)
        f.write_bytes(r.content)
    digest=file_hash(f)
    if META.is_file() and json.loads(META.read_text('utf8'))[name]['sha256']!=digest:
        raise ValueError('Different source revision')
    data=list(load(name))
    print(name,len(data),list(data[0]),flush=True)
    return dict(repo=repo,revision=revision,file=rel,rows=len(data),sha256=digest)
if __name__=='__main__':
    RES.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(3) as pool:
        out=dict(zip(SOURCES,pool.map(get,SOURCES)))
    META.write_text(json.dumps(out,indent=2)+'\n','utf8')
