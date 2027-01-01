"""Build the static, reproducible public browser release. No training examples or base files."""
import hashlib, json, os, re, subprocess, sys, zipfile
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file, save_file

ROOT=Path(__file__).resolve().parents[1]
WEB=ROOT/'web'
CACHE=ROOT/'.cache'/'browser'
REV='e8f8c211226b894fcb81acc59f3b34ba3efd5f42'
BASE='sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
RUNTIME=['compute.js','gpu.js','views.js','model.js','inference.wasm']
PUBLIC=json.loads((ROOT/'releases/approved.json').read_bytes())
if not PUBLIC or not all(re.fullmatch(r'(?:0|[1-9]\d*)(?:\.(?:0|[1-9]\d*)){2}',v) for v in PUBLIC):
    raise ValueError('Expected public versions only')
PUBLIC=sorted(set(PUBLIC),key=lambda v:tuple(map(int,v.split('.'))))
def dumps(d):
    return json.dumps(d,ensure_ascii=False,sort_keys=True,separators=(',',':'))
def digest(data):
    return hashlib.sha256(data).hexdigest()
def check(p,record):
    if not p.is_file() or p.is_symlink() or p.stat().st_size!=record['size']:
        raise ValueError(f'Bad source file {p.name}')
    with p.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=record['sha256']:
            raise ValueError(f'Changed source file {p.name}')
def pack_weights(version,base):
    folder=ROOT/'releases'/version
    record=json.loads((folder/'manifest.json').read_bytes())
    fingerprint=digest(dumps(record).encode())
    if fingerprint!=json.loads((folder/'provenance.json').read_bytes())['fingerprint']:
        raise ValueError('Frozen record changed')
    for name in ['config.json','tagger.safetensors','verifier.safetensors','pi.safetensors','alignment.safetensors']:
        check(folder/'model'/name,record['files']['model/'+name])
    cfg=json.loads((folder/'model'/'config.json').read_bytes())
    if (cfg['model'],cfg['version'],cfg['channel'],cfg['revision'],cfg['encoder'])!=('yandere',version,'public',REV,BASE):
        raise ValueError('Only the approved, public MiniLM skill architecture can be exported')
    cfg.pop('sha256')
    cfg['source']=fingerprint
    cfg['format']='yandere-skill-delta-int8-v1'
    cfg['pi']={k:v for k,v in cfg['pi'].items() if k not in ('standalone','separate')}
    # Each trained layer is stored as the *change* against the official frozen
    # matrix. The package does not contain the encoder, tokenizer or any row of
    # the vocabulary. Use one scale per output channel for learned updates.
    tensors={}
    for file,prefix in [('pi','pi'),('alignment','align'),('verifier','verify'),('tagger','tag')]:
        for key,x in load_file(folder/'model'/(file+'.safetensors')).items():
            if key.startswith('standalone.'):continue
            key=key.removeprefix('skill.')
            name=prefix+'.'+key
            if key.startswith(('intent.','mentions.')):name=key
            if '.backbone.' in name:
                head,base_key=name.split('.backbone.')
                if not base_key.startswith('encoder.layer.'):raise ValueError(base_key)
                name=head+'.'+base_key
                x=x-base[base_key]
                if x.ndim==2:
                    scale=np.maximum(np.max(np.abs(x),axis=1)/127.,1e-14).astype(np.float32)
                    tensors[name+'.step']=scale
                    x=np.rint(x/scale[:,None]).clip(-127,127).astype(np.int8)
            if name in tensors or not np.isfinite(x).all():raise ValueError(name)
            tensors[name]=x
    target=CACHE/version
    target.mkdir(parents=True,exist_ok=True)
    save_file(tensors,target/'weights.safetensors')
    cfg['weights']=digest((target/'weights.safetensors').read_bytes())
    (target/'config.json').write_bytes(dumps(cfg).encode())
    print(version,len(tensors),'tensors',flush=True)
def distribution(version,urls,kernel):
    folder=CACHE/version
    cfg=json.loads((folder/'config.json').read_bytes())
    if cfg['version']!=version or cfg['channel']!='public':raise ValueError(version)
    filename='yandere-'+version+'.zip'
    path=WEB/'models'/filename
    path.parent.mkdir(parents=True,exist_ok=True)
    def write(z,name,data,compression=zipfile.ZIP_DEFLATED):
        zi=zipfile.ZipInfo(name,(2026,1,1,0,0,0))
        zi.external_attr=0o644<<16
        zi.create_system=3
        z.writestr(zi,data,compress_type=compression,compresslevel=5 if compression else None)
    with zipfile.ZipFile(path.with_suffix('.tmp'),'w') as z:
        write(z,'config.json',dumps(cfg).encode(),zipfile.ZIP_STORED)
        data=(folder/'weights.safetensors').read_bytes()
        if digest(data)!=cfg['weights']:raise ValueError('Rebuild weights')
        write(z,'weights.safetensors',data)
        for file in RUNTIME:write(z,file,(WEB/file).read_bytes())
        write(z,'upstream.json',dumps(urls).encode())
        for file in ['run.mjs','README.md']:write(z,file,(ROOT/'browser'/file).read_bytes())
    os.replace(path.with_suffix('.tmp'),path)
    size=path.stat().st_size
    return dict(model='yandere',version=version,name='Yandere',filename=filename,bytes=size,
                url='/models/'+filename,sha256=digest(path.read_bytes()),
                browserBytes=size+sum(u['bytes'] for u in [*urls.values(),kernel]))
def main():
    os.chdir(ROOT)
    if '--package-only' not in sys.argv:
        subprocess.run(['rustc','browser/kernel.rs','--edition=2021','--target','wasm32-unknown-unknown',
            '--crate-type','cdylib','-C','target-feature=+simd128','-C','opt-level=3','-C','panic=abort',
            '-C','strip=symbols','-C','lto=yes','-o','web/inference.wasm'],check=True)
        record=json.loads((ROOT/'releases'/PUBLIC[-1]/'manifest.json').read_bytes())
        path=ROOT/'.cache'/'encoder'/'model.safetensors'
        check(path,record['files']['encoder/model.safetensors'])
        base=load_file(path)
        for v in PUBLIC:pack_weights(v,base)
        del base
    if '--weights-only' in sys.argv:return
    url='https://huggingface.co/'+BASE+'/resolve/'+REV+'/'
    sources=dict(
        tokenizer=dict(url=url+'tokenizer.json',bytes=9081518,sha256='2c3387be76557bd40970cec13153b3bbf80407865484b209e655e5e4729076b8'),
        encoder=dict(url=url+'onnx/model_quint8_avx2.onnx',bytes=118453870,sha256='98a01d88b7de996cdea58c32ca71208c09968d143798814b2ea09d3439dc334f'))
    wasm=(WEB/'inference.wasm').read_bytes()
    kernel=dict(url='/inference.wasm',bytes=len(wasm),sha256=digest(wasm))
    items=[distribution(v,sources,kernel) for v in reversed(PUBLIC)]
    scorefile=ROOT/'reports/compact-scores.json'
    if scorefile.exists():
        scores=json.loads(scorefile.read_bytes())
        suite=digest((ROOT/'dataset/fresh-96.jsonl').read_bytes())
        for item in items:
            s=scores.get(item['version'],{})
            if s.get('archive')!=item['sha256'] or s.get('suite')!=suite:continue
            if s.get('device')!='WASM CPU' or s.get('documents')!=96 or s.get('clean_docs')!=48:
                raise ValueError('Unexpected skill suite')
            keys=('tp','fp','fn','partial_hits','predicted_chars','gold_chars','false_alarm_docs','clean_docs')
            if any(type(s[k]) is not int or s[k]<0 for k in keys):raise ValueError('Invalid counts')
            item['benchmark']={k:s[k] for k in keys}
    js='// Generated from frozen public skill releases by browser/build.py.\n'
    js+='globalThis.DereSources = '+dumps(dict(**sources,kernel=kernel))+';\n'
    js+='globalThis.DereDownloads = '+dumps(items)+';\n'
    (WEB/'downloads.js').write_bytes(js.encode())
    print([(a['filename'],a['bytes'],a['browserBytes']) for a in items])
if __name__=='__main__':main()
