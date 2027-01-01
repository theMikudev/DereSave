"""Model storage contract. Data only, no Python or pickle from the bucket."""
import hashlib, json, os, re, tempfile
from pathlib import Path
DEFAULT_ID='NiklasNK-Creator/deresave'
POINTER='deresave/registry.json'
IDENTIFIER=re.compile(r'[a-z][a-z0-9-]{0,47}')
ONNX_FILES=('model.onnx','tokenizer.json','config.json')
NAMES=('encoder/config.json','encoder/model.safetensors','encoder/tokenizer.json',
       'encoder/special_tokens_map.json','encoder/tokenizer_config.json','model/config.json',
       'model/alignment.safetensors','model/tagger.safetensors','model/pi.safetensors','model/verifier.safetensors')
VERSION=re.compile(r'(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)(?:-(?:alpha|beta|rc)\.[1-9]\d*)?')
def channel_for(version):
    if not VERSION.fullmatch(version):raise ValueError('Invalid model version')
    return 'internal' if '-' in version else 'public'

def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def verify_bucket(api,name):
    if not re.fullmatch(r'[\w.-]+/[\w.-]+',name,re.ASCII) or '..' in name:raise ValueError('Invalid bucket ID')
    bucket=api.bucket_info(name)
    if bucket.private is not True or bucket.id.casefold()!=name.casefold():raise ValueError('Private bucket required')
def validate(record):
    if (set(record)!={'version','files','runtime'} or len(record['version'])>60
            or not VERSION.fullmatch(record['version'])):raise ValueError('Invalid record')
    expected={'yandere-v1':NAMES,'onnx-text-v1':ONNX_FILES}[record['runtime']]
    if set(record['files'])!=set(expected):raise ValueError('Wrong file set')
    for name,item in record['files'].items():
        if not re.fullmatch(r'[a-f0-9]{64}',item['sha256']):raise ValueError('Invalid digest')
        limit=1_800_000_000 if name.endswith('.onnx') else 550_000_000 if name.endswith('.safetensors') else 16_000_000
        if type(item['size'])!=int or not 1<=item['size']<=limit:raise ValueError('Invalid size')
    if sum(x['size'] for x in record['files'].values())>1_900_000_000:raise ValueError('Unsupported size')
def parse(raw):
    if len(raw)>131072:raise ValueError('Invalid registry length')
    manifest=json.loads(raw)
    if manifest.get('schema')!=1 or not 1<=len(manifest['models'])<=64:raise ValueError('Unsupported registry')
    if manifest['default'] not in manifest['models']:raise ValueError('Invalid default')
    for name,item in manifest['models'].items():
        if not IDENTIFIER.fullmatch(name):raise ValueError('Invalid name')
        if item['runtime']=='yandere-v1' and name!='yandere':raise ValueError('Reserved runtime')
        validate(item)
    return manifest
def fingerprint(item):
    return hashlib.sha256(json.dumps(item,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def remote(item):
    return 'deresave/objects/'+item['sha256']
def valid(path,item):
    return not path.is_symlink() and path.is_file() and path.stat().st_size==item['size'] and sha(path)==item['sha256']
def read_registry(api,bucket):
    verify_bucket(api,bucket)
    with tempfile.TemporaryDirectory() as tmp:
        f=Path(tmp)/'registry.json'
        api.download_bucket_files(bucket,[(POINTER,f)],raise_on_missing_files=True)
        if f.stat().st_size>131072:raise ValueError('Registry too large')
        return parse(f.read_bytes())
def prepare(api,bucket,cache,record):
    validate(record)
    cache.mkdir(parents=True,exist_ok=True)
    identity=fingerprint(record)
    folder=cache/('snapshot-'+identity)
    if folder.is_dir() and all(valid(folder/n,i) for n,i in record['files'].items()):return folder
    if folder.exists():raise ValueError('Corrupt snapshot')
    # No remote filenames are ever used to choose a local path.
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        tmp=Path(tmp)
        stage=tmp/'stage'
        for name,item in sorted(record['files'].items()):
            dst=stage/name;dst.parent.mkdir(parents=True,exist_ok=True)
            blob=cache/item['sha256']
            if not valid(blob,item):
                partial=tmp/'download'
                api.download_bucket_files(bucket,[(remote(item),partial)],raise_on_missing_files=True)
                if not valid(partial,item):raise ValueError('Integrity check failed')
                os.replace(partial,blob)
            os.link(blob,dst)
        stage.rename(folder)
    return folder
def load_snapshot(folder,name,record):
    if record['runtime']=='onnx-text-v1':
        from portable import TextModel
        model=TextModel(folder,name,record['version'])
    else:
        cfg=json.loads((folder/'model/config.json').read_text('utf8'))
        if (cfg['version']!=record['version'] or cfg['model']!=name or cfg['channel']!=channel_for(record['version']) or
                cfg['span']['layers'] not in range(1,13) or cfg['pi']['layers'] not in range(1,13)):
            raise ValueError('Incompatible model')
        from guard import Guard
        model=Guard(folder=folder/'model',encoder_dir=folder/'encoder')
    result=model.scan('Sort the selected notes by title.')
    if result['status']=='incomplete':raise RuntimeError('Model warm-up incomplete')
    return model
