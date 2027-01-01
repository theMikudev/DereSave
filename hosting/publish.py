"""Upload verified artifacts, then update the private model index last."""
import argparse, sys, json, os, copy, tempfile
from pathlib import Path
from storage import (NAMES,ONNX_FILES,IDENTIFIER,VERSION,POINTER,DEFAULT_ID,sha,
                     parse,remote,validate,verify_bucket,read_registry,channel_for)
ROOT=Path(__file__).resolve().parents[1]
def encode(x):return (json.dumps(x,sort_keys=True,indent=2)+'\n').encode()
def bundle(path,name='yandere',version=None,encoder=None):
    if not IDENTIFIER.fullmatch(name):raise ValueError('Invalid model identifier')
    if name=='yandere':
        cfg=json.loads((path/'config.json').read_text('utf8'))
        if cfg['model']!=name or cfg['channel']!=channel_for(cfg['version']):
            raise ValueError('Inconsistent identity, version or release channel')
        version=cfg['version']
        encoder=encoder or ROOT/'.cache/encoder'
        files={key:(path if key.startswith('model/') else encoder)/key.split('/')[1] for key in NAMES}
        runtime='yandere-v1'
    else:
        files={key:path/key for key in ONNX_FILES}
        runtime='onnx-text-v1'
    if not version or not VERSION.fullmatch(version):raise ValueError('Use a semantic version')
    if any(v.is_symlink() or not v.is_file() for v in files.values()):raise ValueError('Files missing or linked')
    meta={k:dict(size=v.stat().st_size,sha256=sha(v)) for k,v in files.items()}
    if runtime=='yandere-v1':
        for k,v in meta.items():
            local=files[k].relative_to(ROOT).as_posix()
            if local in cfg['sha256'] and v['sha256']!=cfg['sha256'][local]:raise ValueError('Frozen weights changed')
    record=dict(version=version,runtime=runtime,files=meta)
    validate(record)
    return record,files

def stat(api,bucket,paths):
    return {f.path:f for f in api.get_bucket_paths_info(bucket,list(paths))}

def publish(api,bucket,name,record=None,files=None,*,activate=None,default=False,archive_only=False):
    verify_bucket(api,bucket)
    if not IDENTIFIER.fullmatch(name):raise ValueError('Invalid model')
    if archive_only and (activate or default):raise ValueError('Archive cannot activate or change the default')
    if not record and not (activate and VERSION.fullmatch(activate)):raise ValueError('Invalid version')
    version=record['version'] if record else activate
    archive=f'deresave/models/{name}/{version}.json'
    exists=stat(api,bucket,[archive,POINTER])
    current=read_registry(api,bucket) if POINTER in exists else dict(schema=1,models={},default=name)
    if archive in exists:
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/'entry.json'
            api.download_bucket_files(bucket,[(archive,f)],raise_on_missing_files=True)
            saved=json.loads(f.read_text('utf8'))
            validate(saved)
            if saved['version']!=version or (record and saved!=record):
                raise ValueError('Version already exists with different content')
            record=saved
    if not record:raise ValueError('Unknown version for activation')
    target=copy.deepcopy(current)
    target['models'][name]=record
    if default:target['default']=name
    parse(encode(target))
    needed={remote(item):key for key,item in record['files'].items()}
    stored=stat(api,bucket,needed)
    for k,obj in stored.items():
        if obj.size!=record['files'][needed[k]]['size']:raise ValueError('Object size mismatch')
    upload=[(files[key],k) for k,key in needed.items() if k not in stored] if files else []
    if upload:api.batch_bucket_files(bucket,add=upload)
    uploaded=stat(api,bucket,needed)
    if any(k not in uploaded or uploaded[k].size!=record['files'][v]['size'] for k,v in needed.items()):
        raise RuntimeError('Bucket transfer incomplete')
    if archive not in exists:api.batch_bucket_files(bucket,add=[(encode(record),archive)])
    with tempfile.TemporaryDirectory() as d:
        checked=Path(d)/'archive.json'
        api.download_bucket_files(bucket,[(archive,checked)],raise_on_missing_files=True)
        if json.loads(checked.read_bytes())!=record:raise ValueError('Cannot verify published archive')
    if archive_only:return version,len(upload)
    # Refuse to overwrite someone else's concurrent update. Use a single publisher.
    now=stat(api,bucket,[POINTER])
    if (POINTER in now)!=(POINTER in exists) or (POINTER in now and read_registry(api,bucket)!=current):
        raise RuntimeError('Registry changed. Run again to merge.')
    if target!=current:api.batch_bucket_files(bucket,add=[(encode(target),POINTER)])
    if read_registry(api,bucket)!=target:raise RuntimeError('Cannot verify registry')
    return version,len(upload)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--bucket',default=os.getenv('HF_BUCKET_ID',DEFAULT_ID))
    parser.add_argument('--name',default='yandere')
    parser.add_argument('--folder',type=Path)
    parser.add_argument('--version')
    parser.add_argument('--activate')
    parser.add_argument('--default',action='store_true')
    parser.add_argument('--upload',action='store_true')
    parser.add_argument('--archive-only',action='store_true',help='Stage a version and keep the active registry unchanged')
    args=parser.parse_args()
    if args.archive_only and (args.activate or args.default):parser.error('Use --archive-only without --activate or --default')
    record=files=None
    if not args.activate:
        if not args.folder:
            if args.name!='yandere':parser.error('Pass --folder and --version for an ONNX model')
            sys.path.insert(0,str(ROOT/'lab'))
            from catalog import INTERNAL,CURRENT
            args.folder=ROOT/INTERNAL[CURRENT][0]
        record,files=bundle(args.folder.resolve(),args.name,args.version)
        print(args.name,record['version'],len(files),'files',sum(f.stat().st_size for f in files.values()),'bytes')
    if not args.upload:
        print('Local check only. Add --upload to publish to the private bucket.',args.bucket)
        return
    from huggingface_hub import HfApi
    from access import secret
    api=HfApi(endpoint='https://huggingface.co',token=secret('HF_UPLOAD_TOKEN',optional=True) or True)
    version,count=publish(api,args.bucket,args.name,record,files,activate=args.activate,default=args.default,archive_only=args.archive_only)
    print('Verified archive, registry unchanged:' if args.archive_only else 'Private registry verified:',args.bucket,args.name,version,'uploaded blobs',count)
if __name__=='__main__':main()
