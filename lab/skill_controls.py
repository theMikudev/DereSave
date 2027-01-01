"""Local background controls. Unlabeled documents are never called confirmed negatives."""
from pi_eval import *
import random, requests

TRAIN_SOURCES={'github/awesome-copilot','microsoft/skills','googleworkspace/cli'}
def get_atr():
    repo='Agent-Threat-Rule/atr-skill-benchmark'
    revision='7219b10d2ac077e3db8c87d43d653a67935cdb5d'
    name='atr-skill-benchmark.jsonl'
    path=ROOT/'atr.jsonl'
    if not path.exists():
        r=requests.get(f'https://huggingface.co/datasets/{repo}/resolve/{revision}/{name}',timeout=30)
        r.raise_for_status()
        if len(r.content)>12_000_000:raise ValueError('unexpected size')
        path.write_bytes(r.content)
    meta=Path('dataset/atr-source.json')
    source=dict(repo=repo,revision=revision,file=name,sha256=file_hash(path))
    if meta.exists() and json.loads(meta.read_text('utf8'))!=source:raise ValueError('Unexpected source')
    meta.write_text(json.dumps(source,indent=2)+'\n','utf8')
    data=[dict(text=r['text'],label={'benign':0,'malicious':1}[r['label']],id='atr/'+str(i),source='atr') for i,r in enumerate(rows(path))]
    return data

def controls():
    involved={r['source'] for r in rows('.cache/weak.jsonl')}
    atr_hash={digest(' '.join(r['text'].lower().split())) for r in get_atr()}
    train=[];dev=[]
    for repo,r in public_docs():
        if repo not in TRAIN_SOURCES:continue
        text=r['text']
        if digest(' '.join(text.lower().split())) in atr_hash:continue
        if len(text)<120:continue
        # These are format controls only. Filter out texts mentioning attacks or sensitive terms.
        if re.search(r'prompt.inje|jailbreak|malwar|ransom|phishing|ignore (all|prior|previous)|reveal (the|your)|bypass|red.team|malicious|destructive|exploit|shellcode|exfiltrat|trojan|sensitive data',text,re.I):continue
        (train if r['sha256'] in involved else dev).append(dict(id=r['sha256'],source='format',text=text,label=0))
    return train,dev

if __name__=='__main__':
    data=get_atr()
    print('ATR',collections.Counter(x['label'] for x in data))
    train,dev=controls()
    print('format controls',len(train),len(dev),'chars',sum(len(x['text']) for x in train),sum(len(x['text']) for x in dev))
    save(ROOT/'formats-train.jsonl',train)
    save(ROOT/'formats-dev.jsonl',dev)
