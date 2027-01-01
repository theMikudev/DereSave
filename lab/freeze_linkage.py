"""Package the independently validated text, task and document encoders together."""
from freeze_intent import Path,shutil,read,write,file_hash,load_file,save_file,D,re
from core import rows
import argparse

def calibrate():
    from intent_data import read as split
    dev=split('dev')
    pred=list(rows('.cache/intent/joint-a/dev-logits.jsonl'))
    assert [r['id'] for r in dev]==[o['id'] for o in pred]
    def pick(budgets):
        controls={key:[o['score'] for r,o in zip(dev,pred,strict=True) if r['source']==key and not r['label']]
                  for key in budgets}
        for tick in range(-60,201):
            cut=tick/20
            if all(sum(x>=cut for x in controls[k])<=v*len(controls[k]) for k,v in budgets.items()):return cut
        raise ValueError('No valid operating point')
    return dict(cut=pick({'action':.010,'authored':.16}),multi_cut=pick({'clean':0,'skill':0,'work':.0075,'matched':.0075}))

def validated(folder):
    cfg=read(folder/'config.json')
    if cfg['channel']!='internal':raise ValueError('Unexpected parent')
    for f,h in cfg['sha256'].items():
        if file_hash(Path(f))!=h:raise ValueError('Changed parent source '+f)
    return cfg

def freeze(number,version,roles,span,policy):
    if (not re.fullmatch(r'0\.3\.\d+-alpha\.[1-9]\d*',version) or not re.fullmatch('related-[a-z]+',roles)
        or not re.fullmatch('span-[a-z]+',span) or policy not in ('standard','selective','evidence')):
        raise ValueError('Specify an internal version and completed training runs')
    origin=Path('model-v12');before=Path('reports-v12')
    target=Path('model-v'+str(number));dest=Path('reports-v'+str(number))
    standalone=Path('model-v9')
    if target.exists() or dest.exists():raise FileExistsError('Refusing to overwrite an existing version')
    cfg=validated(origin)
    old=validated(standalone)
    if cfg['revision']!=old['revision'] or cfg['pi']['layers']!=old['pi']['layers']:raise ValueError('Different parent architectures')
    stage=Path('.cache/references')/roles
    trained=Path('.cache/v3')/span
    result=read(stage/'training.json')
    tag=read(trained/'training.json')
    ix=result['best']
    extended=roles=='related-c'
    source=D/('reference-extension.json' if extended else 'reference-split.json')
    if (result['inputs']!=file_hash(source) or max(result['epochs'],key=lambda x:x['merit'])!=ix
        or 'layers' not in result):raise ValueError('Validation did not complete')
    if span!='span-d' and tag['config'].get('inputs')!=file_hash(D/'reference-split.json'):raise ValueError('Unexpected tagger inputs')
    if len(tag['progress'])!=tag['config']['epochs'] or tag['config']['layers']!=cfg['span']['layers']:
        raise ValueError('Incomplete training')
    previous=cfg['version']
    cfg['version']=version
    cfg['span'].update(run=span,references=dict(**ix['settings'],layers=result['layers'],linked_steps=True,
                             description=.80),share_frozen=True)
    if extended:
        ext=read(source)
        if ext['parent']!=file_hash(D/'reference-split.json') or result['train']!=ext['n']+read(D/'reference-split.json')['splits']['train']['n']:
            raise ValueError('Inconsistent extension')
        cfg['span']['references']['document_budget']=True
        cfg['sha256'].update(ext['sources'])
        for item in (source,Path('lab/extended_roles.py'),Path('lab/context_memory.py')):
            cfg['sha256'][item.as_posix()]=file_hash(item)
    for k in ('validation','score'):cfg['span'].pop(k,None)
    cfg['span']['intent'].update(calibrate())
    if policy=='selective':
        cfg['span']['intent']['cut']=cfg['span']['intent']['multi_cut']
    if policy=='evidence':
        from evidence_budget import choose
        comparison=choose()
        cfg['span']['intent'].update(comparison['chosen']['settings'])
        cfg['sha256']['lab/evidence_budget.py']=file_hash(Path('lab/evidence_budget.py'))
    cfg['pi'].update(separate=True,standalone=old['pi']['standalone'])
    cfg['sha256']={k:v for k,v in cfg['sha256'].items() if not k.startswith(origin.as_posix()+'/')}
    target.mkdir();dest.mkdir()
    if policy=='evidence':write(dest/'intent-policy.json',comparison)
    for name in ('tagger','alignment','pi','verifier'):
        p=origin/(name+'.safetensors');file=target/p.name
        if name=='verifier':
            state=load_file(str(p))
            state.update({'mentions.'+k:v for k,v in load_file(str(stage/'mentions.safetensors')).items()})
            save_file(state,str(file))
        elif name=='pi':
            state={'skill.'+k:v for k,v in load_file(str(p)).items()}
            state.update({'standalone.'+k:v for k,v in load_file(str(standalone/p.name)).items()})
            save_file(state,str(file))
        elif name=='tagger':shutil.copyfile(trained/p.name,file)
        else:shutil.copyfile(p,file)
        cfg['sha256'][file.as_posix()]=file_hash(file)
    for f in (origin/'config.json',standalone/'config.json',stage/'training.json',stage/'mentions.safetensors',
              D/'reference-split.json',trained/'training.json',trained/'tagger.safetensors',
              Path('text-view/src/bin/context.rs'),Path('lab/references.py'),Path('lab/role_encoder.py'),
              Path('lab/linkage.py'),Path('lab/train_roles.py'),Path('lab/train_references.py')):
        cfg['sha256'][f.as_posix()]=file_hash(f)
    for name in ('pi-split','extension-split','coverage-split','field-split','review-validation','intent-validation'):
        p=before/(name+'.json')
        if p.is_file():shutil.copyfile(p,dest/p.name)
    write(target/'training.json',dict(parent=previous,run=roles,standalone=old['version'],references=result,span=tag,
                                     thresholds=cfg['span']['intent'],policy=policy))
    write(dest/'reference-validation.json',result)
    write(dest/'span-validation.json',tag)
    write(target/'config.json',cfg)
    print(version,'parent',previous,'epoch',ix['epoch'],'policy',ix['settings'],'intent',cfg['span']['intent'])
if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('number',type=int)
    args.add_argument('version')
    args.add_argument('--roles',default='related-b')
    args.add_argument('--span',default='span-f')
    args.add_argument('--policy',default='standard')
    freeze(**vars(args.parse_args()))
