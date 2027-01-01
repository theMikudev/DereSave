"""Verify the exact public tree before a direct static Vercel deployment."""
import json,re,hashlib,zipfile,sys
from pathlib import Path
from build import WEB,ROOT,RUNTIME,digest,PUBLIC
files=set(RUNTIME+['api/inference.mjs','api/playground.mjs','app.js','art.js','downloads.js','engine.js',
    'i18n.js','icon.svg','index.html','lib/public-scan.mjs','lib/released.mjs','lib/studio.mjs','playground.js',
    'releases.js','scan-worker.js','style.css','vercel.json'])
def main():
    downloaded=(WEB/'downloads.js').read_text('utf8')
    packages=json.loads(downloaded.split('globalThis.DereDownloads = ')[1].strip().rstrip(';'))
    sources=json.loads(downloaded.split('globalThis.DereSources = ')[1].split(';\n')[0])
    assert sources['kernel']['sha256']==digest((WEB/'inference.wasm').read_bytes())
    published=json.loads((WEB/'lib/released.mjs').read_text('utf8').split('export const released = ')[1].strip().rstrip(';'))
    catalog=json.loads((WEB/'releases.js').read_text('utf8').split('const modelVersions = ')[1].strip().rstrip(';'))
    assert [v['version'] for v in packages]==PUBLIC[::-1]
    assert [v['version'] for v in published]==PUBLIC
    assert sorted(v['version'] for v in catalog)==PUBLIC
    assert all(v['channel']=='public' and v['evidence'] for v in catalog)
    assert 'data-channel="public"' in (WEB/'index.html').read_text('utf8')
    blocked=re.compile(r'\d+\.\d+\.\d+-(?:alpha|beta|rc)|Yandere Lab|hf_[A-Za-z0-9]{20,}|\bms-[a-f0-9]{8}-|-----BEGIN PRIVATE KEY|D:\\NextGen|\.cache/|\.dpapi')
    for f in files:
        if f.endswith('.wasm'):continue
        txt=(WEB/f).read_text('utf8')
        assert not blocked.search(txt),f
        if f not in ('lib/released.mjs','downloads.js'):assert not re.search(r'\b[a-f0-9]{64}\b',txt),f
    for v in packages:
        name='models/yandere-'+v['version']+'.zip'
        assert v['url']=='/'+name and v['filename']==Path(name).name
        p=WEB/name
        assert p.stat().st_size==v['bytes'] and digest(p.read_bytes())==v['sha256']
        assert v['browserBytes']==v['bytes']+sum(f['bytes'] for f in sources.values())
        files.add(name)
        with zipfile.ZipFile(p) as z:
            assert sorted(z.namelist())==sorted(RUNTIME+['config.json','README.md','weights.safetensors','upstream.json','run.mjs'])
            config=json.loads(z.read('config.json'))
            assert config['source']==next(i['fingerprint'] for i in published if i['version']==v['version'])
            assert config['version']==v['version'] and config['channel']=='public' and config['model']==v['model']=='yandere'
            assert 'sha256' not in config and digest(z.read('weights.safetensors'))==config['weights']
            assert json.loads(z.read('upstream.json'))=={k:val for k,val in sources.items() if k!='kernel'}
            for f in RUNTIME:assert z.read(f)==(WEB/f).read_bytes()
            for f in ['README.md','run.mjs']:assert z.read(f)==(ROOT/'browser'/f).read_bytes()
    actual=set()
    for path in WEB.rglob('*'):
        assert not path.is_symlink() and not getattr(path,'is_junction',lambda:False)()
        if path.is_file() and path.relative_to(WEB).parts[0]!='.vercel':actual.add(path.relative_to(WEB).as_posix())
    assert files==actual,files^actual
    total=sum((WEB/f).stat().st_size for f in actual)
    print(len(files),'public files',total,'bytes',PUBLIC,'archive integrity and release fingerprints OK')
if __name__=='__main__':main()
