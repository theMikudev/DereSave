"""Read the Rust transport over private pipes. Only offsets and classifications leave this module."""
from pathlib import Path
from dataclasses import dataclass
import json,os,subprocess
BIN=Path(__file__).resolve().parents[1]/'text-view'/'target'/'release'/('yandere-view.exe' if os.name=='nt' else 'yandere-view')
LIMIT=262144

@dataclass
class Source:
    text:str
    origins:list
    bounds:tuple|None
    encoding:tuple
    def original(self,a,b):
        if not (0<=a<b<=len(self.text)):raise ValueError('Invalid source interval')
        if self.origins:return self.origins[a],self.origins[b-1]+1
        return a,b

def inspect_text(text,*,distinguish_words=False):
    if not BIN.is_file():raise RuntimeError('Build text-view with cargo build --release --locked --manifest-path text-view/Cargo.toml')
    raw=text.encode('utf8')
    if len(raw)>LIMIT:raise ValueError('Document exceeds 256 KiB')
    result=subprocess.run([str(BIN)]+(['--distinguish-words'] if distinguish_words else []),input=raw,stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True,
                          timeout=12,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    return json.loads(result.stdout)

def inspect_batch(texts,*,distinguish_words=False):
    if len(texts)>512:raise ValueError('Split batch first')
    raw=b''.join((json.dumps(s,ensure_ascii=False)+'\n').encode('utf8') for s in texts)
    if any(len(s.encode('utf8'))>LIMIT for s in texts):raise ValueError('Document exceeds 256 KiB')
    result=subprocess.run([str(BIN),'--batch']+(['--distinguish-words'] if distinguish_words else []),input=raw,stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True,
                          timeout=45,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    parsed=[json.loads(line) for line in result.stdout.split(b'\n') if line]
    if len(parsed)!=len(texts):raise ValueError('Incomplete batch')
    return parsed

def views(text,prepared=None,*,typography=False,distinguish_words=False):
    """Preserve raw offsets, including when nested decoded material has its own offsets."""
    all_views=[];signals=[];incomplete=False
    roots=[(text,None,())]
    size=0
    for raw,carrier,path in roots:
        data=prepared if not path and prepared is not None else inspect_text(raw,distinguish_words=distinguish_words)
        incomplete|=data['incomplete']
        reading=data.get('reading') if typography else None
        original=Source(data['text'],data['origins'],carrier,path)
        records=data['records']
        if reading:
            # Score a single reading per payload. Alternate formatting is recorded,
            # never a reason to raise a content alert in its own right.
            alternate=Source(reading['text'],reading['origins'],carrier,path)
            records=sorted(records+reading['records'],key=lambda r:(r['start'],r['end']))
            incomplete|=reading['incomplete']
            all_views.append(alternate)
        else:all_views.append(original)
        for rec in records:
            region=carrier or (rec['start'],rec['end'])
            kind=rec['kind']
            item=dict(start=region[0],end=region[1],kind=kind)
            if path:item.update(inside=list(path))
            if len(signals)>=2048:incomplete=True;continue
            if signals and signals[-1]['kind']==kind and signals[-1]['end']==item['start'] and 'payload' not in rec:
                signals[-1]['end']=item['end']
            else:signals.append(item)
            if 'payload' not in rec:continue
            size+=len(rec['payload'].encode('utf8'))
            if len(path)>=2 or len(roots)>=65 or size>LIMIT:
                incomplete=True;continue
            roots.append((rec['payload'],region,path+(kind,)))
    return all_views,signals,incomplete

def effect_batch(texts):
    """Return bounded numeric evidence for co-occurring effects in Markdown sections."""
    output=[]
    for i in range(0,len(texts),64):
        part=texts[i:i+64]
        if any(len(s.encode('utf8'))>LIMIT for s in part):raise ValueError('Document exceeds 256 KiB')
        raw=b''.join((json.dumps(s,ensure_ascii=False)+'\n').encode('utf-8') for s in part)
        result=subprocess.run([str(BIN),'--impact'],input=raw,stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True,
                             timeout=60,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        batch=[json.loads(line) for line in result.stdout.split(b'\n') if line]
        if len(batch)!=len(part):raise ValueError('Incomplete impact batch')
        output.extend(batch)
    return output
