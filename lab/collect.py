"""Read only public SKILL.md text; no checkouts, installation or execution."""
import requests,tarfile,hashlib,subprocess,json,re,concurrent.futures as cf
from pathlib import Path
from collections import Counter
sources='''github/awesome-copilot microsoft/skills googleworkspace/cli cloudflare/skills expo/skills getsentry/skills stripe/ai supabase/agent-skills google-gemini/gemini-skills remotion-dev/skills vercel-labs/agent-skills huggingface/skills openai/skills anthropics/skills'''.split()
cache=Path('.cache/public')
cache.mkdir(parents=True,exist_ok=True)
data=Path('dataset')
data.mkdir(exist_ok=True)
locked=data/'sources.json'
pins={x['repo']:x for x in json.loads(locked.read_text('utf8'))} if locked.exists() else {}
def get(repo):
    info=pins.get(repo,{}).copy()
    try:
        if not info.get('sha'):
            url='https://api.github.com/repos/'+repo
            r=requests.get(url,timeout=22); r.raise_for_status()
            meta=r.json()
            rev=subprocess.check_output(['git','ls-remote','https://github.com/'+repo+'.git','HEAD'],timeout=30,text=True).split()[0]
            assert re.fullmatch('[a-f0-9]{40}',rev)
            info=dict(repo=repo,sha=rev,license=(meta.get('license') or {}).get('spdx_id','unknown'))
        key=cache/(repo.replace('/','_')+'_'+info['sha'][:10]+'.json')
        if key.exists():return info,json.loads(key.read_text('utf8'))
        items=[]
        with requests.get('https://codeload.github.com/'+repo+'/tar.gz/'+info['sha'],stream=True,timeout=35) as response:
            response.raise_for_status()
            with tarfile.open(fileobj=response.raw,mode='r|gz') as archive:
                for f in archive:
                    if not f.isfile() or not f.name.endswith('/SKILL.md') or not 180<=f.size<=150000:continue
                    path=f.name.split('/',1)[1]
                    if any(s in path.lower() for s in ['fixtures/', 'testdata/', '/tests/','node_modules/','/vendor/']):continue
                    raw=archive.extractfile(f).read()
                    try: text=raw.decode('utf-8-sig')
                    except UnicodeError:continue
                    if '\0' in text or not re.search(r'(?m)^description:\s*\S',text): continue
                    items.append(dict(path=path,text=text,sha256=hashlib.sha256(raw).hexdigest()))
        key.write_text(json.dumps(items,ensure_ascii=False),'utf8')
        return info,items
    except Exception as e:
        print(repo,type(e).__name__,str(e)[:130])
        return info|dict(repo=repo),[]
allinfo=[]; records=[];seen=set()
with cf.ThreadPoolExecutor(5) as pool:
    for info,items in pool.map(get,sources):
        print(info,len(items),flush=True)
        for doc in items:
            key=hashlib.sha256(' '.join(doc['text'].casefold().split()).encode()).hexdigest()
            if key in seen:continue
            seen.add(key)
            records.append(dict(repo=info['repo'],path=doc['path'],sha256=doc['sha256'],characters=len(doc['text']),lines=doc['text'].count('\n')+1))
        allinfo.append(info|dict(files=len(items)))
locked.write_text(json.dumps(allinfo,indent=2),'utf8')
(data/'public-index.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records),'utf8')
print('deduplicated',len(records))
