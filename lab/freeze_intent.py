"""Attach a validated, versioned task comparison branch without changing earlier weights."""
from pathlib import Path
import json,shutil,re,argparse
from core import D
from pi_sources import file_hash
from safetensors.torch import load_file,save_file

def read(f):return json.loads(Path(f).read_bytes())
def write(f,d):Path(f).write_text(json.dumps(d,indent=2,allow_nan=False)+'\n','utf8')

def freeze(parent,number,version,run):
    if not re.fullmatch(r'0\.2\.\d+-alpha\.[1-9]\d*',version) or not re.fullmatch('joint-[a-z]+',run):
        raise ValueError('Specify an internal version and a completed run')
    origin=Path('model-v'+str(parent))
    before=Path('reports-v'+str(parent))
    target=Path('model-v'+str(number))
    dest=Path('reports-v'+str(number))
    if target.exists() or dest.exists():raise FileExistsError('Refusing to overwrite an existing version')
    cfg=read(origin/'config.json')
    if cfg['channel']!='internal' or 'intent' in cfg['span']:raise ValueError('Unexpected parent')
    for f,h in cfg['sha256'].items():
        if file_hash(Path(f))!=h:raise ValueError('Changed parent source '+f)
    stage=Path('.cache/intent')/run
    result=read(stage/'training.json')
    ix=result['best']
    if (result['config']['epochs']!=len(result['epochs']) or result['config']['source']!=file_hash(D/'intent-training.json')
        or max(result['epochs'],key=lambda x:x['merit'])!=ix):
        raise ValueError('Training and validation not finished')
    previous=cfg['version']
    cfg['version']=version
    cfg['span']['intent']=dict(layers=result['config']['layers'],cut=ix['cut'])
    cfg['sha256']={k:v for k,v in cfg['sha256'].items() if not k.startswith(origin.as_posix()+'/')}
    target.mkdir();dest.mkdir()
    for name in ('tagger','alignment','pi','verifier'):
        p=origin/(name+'.safetensors');file=target/p.name
        if name=='alignment':
            state=load_file(str(p))
            state.update({'intent.'+k:v for k,v in load_file(str(stage/'intent.safetensors')).items()})
            save_file(state,str(file))
        else:shutil.copyfile(p,file)
        cfg['sha256'][file.as_posix()]=file_hash(file)
    for f in (origin/'config.json',stage/'training.json',stage/'intent.safetensors',stage/'dev-logits.jsonl',
              D/'intent-split.json',D/'intent-training.json',Path('lab/intent.py'),Path('lab/train_intent.py')):
        cfg['sha256'][f.as_posix()]=file_hash(f)
    for name in ('pi-split','extension-split','coverage-split','field-split','review-validation','span-validation'):
        p=before/(name+'.json')
        if p.is_file():shutil.copyfile(p,dest/p.name)
    write(target/'training.json',dict(parent=previous,run=run,intent=result))
    write(dest/'intent-validation.json',result)
    write(target/'config.json',cfg)
    print(version,'parent',previous,'epoch',ix['epoch'],'cut',ix['cut'],'dev utility',ix['merit'])
if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('parent',type=int)
    args.add_argument('number',type=int)
    args.add_argument('version')
    args.add_argument('--run',default='joint-a')
    freeze(**vars(args.parse_args()))
