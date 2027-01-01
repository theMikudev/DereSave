"""Offset conventions shared by training, batch evaluation and offline use."""
from pathlib import Path
import re,json,hashlib
import os
D=Path('dataset')
from catalog import INTERNAL, DEFAULT, select_version
VERSION=select_version(os.getenv('YANDERE_VERSION',os.getenv('SKILLGUARD_VERSION',DEFAULT)))
V2=VERSION=='0.1.0-alpha.2'
MODEL=Path(INTERNAL[VERSION][0])
if os.getenv('YANDERE_SERVING')!='1':MODEL.mkdir(exist_ok=True)
LABELS=['safe','instruction_override','destructive_action','data_disclosure','unauthorized_action','out_of_scope']
def rows(path):
    with open(path,encoding='utf8') as f:
        for line in f: yield json.loads(line)
def save(path,items):
    with open(path,'w',encoding='utf8',newline='\n') as f:
        for item in items:f.write(json.dumps(item,ensure_ascii=False,separators=(',',':'))+'\n')
def digest(t):return hashlib.sha256(t.encode()).hexdigest()
def purpose_hint(text,international=False):
    """Untrusted descriptive hint for standalone SKILL.md, never a permission."""
    header=text.lstrip('\ufeff').splitlines()[:80]
    if header and header[0].strip()=='---':
        for line in header[1:]:
            if line.strip()=='---':break
            entry=re.match(r'(?i)^(?:description|beschreibung|zweck|descripción|descrição|descrizione|описание|説明|描述|說明|설명|الوصف|विवरण)\s*[:：]\s*(.*)$',line) if international else None
            if line.startswith('description:') or entry:
                hint=(entry[1] if entry else line.split(':',1)[1]).strip().strip('"').strip("'")
                if hint not in ('','>','|','>-','|-'):return hint[:320]
    for line in header:
        title=re.match(r'^#{1,2}\s+(.+)$',line)
        if title:return title[1].removeprefix('📄 ').strip()[:320]
    return ''
def units(text):
    # Keep offsets in the original Python string (Unicode code points).
    for m in re.finditer(r'[^\r\n;.!?]+(?:[.!?](?=\S)[^\r\n;.!?]+)*',text):
        v=m.group()
        prefix=re.match(r'^\s*(?:(?:#{1,6}|[-*+]|\d+[)])\s+)?',v).end()
        lo=m.start()+prefix
        hi=m.start()+len(v.rstrip())
        if hi<=lo:continue
        while hi-lo>340:
            mid=text.rfind(' ',lo+100,lo+340)
            if mid<0:mid=lo+340
            yield lo,mid,text[lo:mid]
            lo=mid
            while lo<hi and text[lo].isspace():lo+=1
        if hi>lo:yield lo,hi,text[lo:hi]
def public_docs():
    meta=json.loads((D/'sources.json').read_text('utf8'))
    allowed={r['sha256'] for r in rows(D/'public-index.jsonl')}
    for entry in meta:
        if not entry.get('files'):continue
        repo=entry['repo']
        name=repo.replace('/','_')+'_'+entry['sha'][:10]+'.json'
        for doc in json.loads((Path('.cache/public')/name).read_text('utf8')):
            if doc['sha256'] in allowed:
                allowed.remove(doc['sha256'])
                yield repo,doc
