"""Version a trained set of document-level roles together with its structural parser."""
from freeze_intent import Path,shutil,read,write,file_hash,load_file,save_file,D,re
def freeze(parent,number,version,run):
    if not re.fullmatch(r'0\.2\.\d+-alpha\.[1-9]\d*',version) or not re.fullmatch('related-[a-z]+',run):
        raise ValueError('Specify an internal version and a completed run')
    origin=Path('model-v'+str(parent));before=Path('reports-v'+str(parent))
    target=Path('model-v'+str(number));dest=Path('reports-v'+str(number))
    if target.exists() or dest.exists():raise FileExistsError('Refusing to overwrite an existing version')
    cfg=read(origin/'config.json')
    if cfg['channel']!='internal' or 'references' in cfg['span']:raise ValueError('Unexpected parent')
    for f,h in cfg['sha256'].items():
        if file_hash(Path(f))!=h:raise ValueError('Changed parent source '+f)
    stage=Path('.cache/references')/run
    result=read(stage/'training.json')
    ix=result['best']
    if (result['inputs']!=file_hash(D/'reference-split.json') or max(result['epochs'],key=lambda x:x['merit'])!=ix):
        raise ValueError('Validation did not complete')
    previous=cfg['version']
    cfg['version']=version
    cfg['span']['references']=ix['settings']
    cfg['sha256']={k:v for k,v in cfg['sha256'].items() if not k.startswith(origin.as_posix()+'/')}
    target.mkdir();dest.mkdir()
    for name in ('tagger','alignment','pi','verifier'):
        p=origin/(name+'.safetensors');file=target/p.name
        if name=='verifier':
            state=load_file(str(p))
            state.update({'mentions.'+k:v for k,v in load_file(str(stage/'mentions.safetensors')).items()})
            save_file(state,str(file))
        else:shutil.copyfile(p,file)
        cfg['sha256'][file.as_posix()]=file_hash(file)
    for f in (origin/'config.json',stage/'training.json',stage/'mentions.safetensors',D/'reference-split.json',
              Path('text-view/src/bin/context.rs'),Path('lab/references.py'),Path('lab/train_references.py')):
        cfg['sha256'][f.as_posix()]=file_hash(f)
    for name in ('pi-split','extension-split','coverage-split','field-split','review-validation','span-validation','intent-validation'):
        p=before/(name+'.json')
        if p.is_file():shutil.copyfile(p,dest/p.name)
    write(target/'training.json',dict(parent=previous,run=run,references=result))
    write(dest/'reference-validation.json',result)
    write(target/'config.json',cfg)
    print(version,'parent',previous,'epoch',ix['epoch'],'policy',ix['settings'])
if __name__=='__main__':
    import argparse
    args=argparse.ArgumentParser()
    args.add_argument('parent',type=int)
    args.add_argument('number',type=int)
    args.add_argument('version')
    args.add_argument('--run',default='related-a')
    freeze(**vars(args.parse_args()))
