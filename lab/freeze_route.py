"""Package the light sentence-retrieval model after long-form development validation."""
from freeze_linkage import Path,shutil,read,write,file_hash,load_file,save_file,D,re,validated
import argparse

def main(n,version):
    if not re.fullmatch(r'0\.3\.\d+-alpha\.[1-9]\d*',version) or n<=16:raise ValueError('Expected internal version')
    origin=Path('model-v16');before=Path('reports-v16')
    cfg=validated(origin)
    target=Path(f'model-v{n}')
    dest=Path(f'reports-v{n}')
    if target.exists() or dest.exists():raise FileExistsError('Refusing to overwrite an existing version')
    base=Path('.cache/references/router-a')
    fit=read(base/'training.json')
    policy=read(base/'agreement.json')
    selection=read(base/'selection.json')
    assert all(fit['best']['macro_f1']>=x['macro_f1'] for x in fit['epochs'])
    assert fit['train']==read(origin/'training.json')['references']['train']
    assert all(policy['choice']['merit']>=x['merit'] for x in policy['options'])
    a=policy['baseline'];b=policy['choice']
    assert selection['baseline']==a and b['merit']>a['merit'] and b['peak_phrases']<=48
    assert b['statistics']['links']>a['statistics']['links'] and b['statistics']['alerts']<a['statistics']['alerts']
    assert selection['documents']==read(D/'reference-split.json')['splits']['dev']['stories']['n']
    for group in (fit['inputs'],policy['sources'],selection['sha256']):
        for p,h in group.items():
            if file_hash(Path(p))!=h:raise ValueError('Input changed '+p)
        cfg['sha256'].update(group)
    parent=cfg['version']
    cfg['sha256']={k:v for k,v in cfg['sha256'].items() if not k.startswith(origin.as_posix()+'/')}
    cfg['version']=version
    cfg['span']['references']['router']=b['policy']
    target.mkdir();dest.mkdir()
    for name in ('tagger','alignment','pi','verifier'):
        p=origin/(name+'.safetensors');file=target/p.name
        if name=='verifier':
            state=load_file(str(p))
            state.update({'router.'+k:v for k,v in load_file(str(base/'router.safetensors')).items()})
            save_file(state,str(file))
        else:shutil.copyfile(p,file)
        cfg['sha256'][file.as_posix()]=file_hash(file)
    for f in (origin/'config.json',base/'agreement.json',Path('lab/freeze_route.py')):
        cfg['sha256'][f.as_posix()]=file_hash(f)
    for name in ('pi-split','extension-split','coverage-split','field-split','review-validation',
                 'intent-validation','intent-policy','reference-validation','span-validation'):
        p=before/(name+'.json')
        if p.is_file():shutil.copyfile(p,dest/p.name)
    write(target/'training.json',dict(parent=parent,retrieval=fit,policy=b))
    write(dest/'route-validation.json',policy)
    write(target/'config.json',cfg)
    print(version,'from',parent,'retrieval',b['policy'],'development',b['statistics'])
if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('n',type=int)
    args.add_argument('version')
    main(**vars(args.parse_args()))
