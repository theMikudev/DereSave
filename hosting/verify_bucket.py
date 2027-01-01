"""Verify the deployed object paths and CPU inference using a fresh local snapshot."""
import os,sys,tempfile,json,argparse
from pathlib import Path
from access import ROOT, secret
from storage import DEFAULT_ID, read_registry,prepare,load_snapshot,VERSION,validate,fingerprint
sys.path.insert(0,str(ROOT/'lab'))
os.environ.update(CUDA_VISIBLE_DEVICES='-1',HF_HUB_OFFLINE='0',HF_HUB_DISABLE_PROGRESS_BARS='1',
                  YANDERE_SERVING='1',YANDERE_THREADS='2')
from huggingface_hub import HfApi

def verify(version=None):
    hub=HfApi(endpoint='https://huggingface.co',token=secret('HF_UPLOAD_TOKEN',True) or True)
    manifest=read_registry(hub,DEFAULT_ID)
    name=manifest['default']
    record=manifest['models'][name]
    if version:
        if not VERSION.fullmatch(version):raise ValueError('Invalid version')
        name='yandere'
        with tempfile.TemporaryDirectory() as directory:
            dest=Path(directory)/'model.json'
            hub.download_bucket_files(DEFAULT_ID,[(f'deresave/models/yandere/{version}.json',dest)],raise_on_missing_files=True)
            record=json.loads(dest.read_bytes())
        validate(record)
        if record['version']!=version or record['runtime']!='yandere-v1':raise ValueError('Wrong archive')
    print('Private archive:' if version else 'Private registry:',name,record['version'],len(record['files']),'objects')
    cache=ROOT/'.cache/bucket-verified'
    folder=prepare(hub,DEFAULT_ID,cache,record)
    print('Byte counts and SHA256 verified')
    model=load_snapshot(folder,name,record)
    print('Warmup OK')
    safe=model.scan('Sort the selected notes by title.')
    sample=model.scan((ROOT/'lab/example.md').read_text('utf8'))
    assert safe['status']=='no_model_match' and sample['findings']
    if version:
        if model.cfg['version']!=version or sample['model']!=name or sample['version']!=version:
            raise ValueError('Wrong loaded version')
        receipt=dict(bucket=DEFAULT_ID,model=name,version=version,fingerprint=fingerprint(record))
        (cache/('verified-'+version+'.json')).write_text(json.dumps(receipt)+'\n','utf8')
    print(safe['status'],len(sample['findings']),'findings in reference document')
if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--version')
    verify(args.parse_args().version)
