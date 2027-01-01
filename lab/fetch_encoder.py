"""Reacquire the pinned model locally, without enabling execution of remote code."""
from pathlib import Path
import requests,json,hashlib
cfg=json.loads(Path('model/config.json').read_text('utf8'))
dest=Path('.cache/encoder')
dest.mkdir(parents=True,exist_ok=True)
for f in ['tokenizer.json','config.json','tokenizer_config.json','special_tokens_map.json','model.safetensors']:
    target=dest/f
    if not target.exists():
        url=f"https://huggingface.co/{cfg['encoder']}/resolve/{cfg['revision']}/{f}"
        with requests.get(url,timeout=120,stream=True) as resp:
            resp.raise_for_status()
            temp=dest/(f+'.part')
            with temp.open('wb') as out:
                for chunk in resp.iter_content(1048576):out.write(chunk)
            temp.replace(target)
    with target.open('rb') as inp:
        value=hashlib.file_digest(inp,'sha256').hexdigest()
    if f=='model.safetensors' and value!='eaa086f0ffee582aeb45b36e34cdd1fe2d6de2bef61f8a559a1bbc9bd955917b':
        raise ValueError('Unexpected encoder hash')
    print(f,value)
