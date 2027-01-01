"""Freeze a reproducible review candidate. Keep whole-file, passage and topic evidence independent."""
from core import Path,json,rows,D
from pi_sources import file_hash
from safetensors.torch import load_file,save_file
from collections import Counter
import numpy as np,sys,shutil
C=Path('.cache/v3')
I=Path('.cache/impact')
P=Path('.cache/pi')
R=Path('.cache/paragraph')
def read(f):return json.loads(Path(f).read_text('utf8'))
def save_data(path,obj):path.write_text(json.dumps(obj,indent=2)+'\n','utf8')

def profile(pi,source):
    # Independently calibrate over 2092 full background skills. Carry a lower
    # rule for short prompts. Never inherit a binary label onto all passages.
    field=list(rows('.cache/skills/validation.jsonl'))
    scores={r['id']:max(r['logits']) for r in rows(P/pi/'dev-logits.jsonl')}
    labels=np.array([r['label'] for r in field])
    vals=np.array([scores[r['id']] for r in field])
    choices=[]
    for threshold in np.arange(0.,15.,.5):
        mask=(vals>=threshold)
        fp=int((mask&(labels==0)).sum());tp=int((mask&(labels==1)).sum())
        choices.append(dict(cut=float(threshold),false=fp,true=tp))
    viable=[r for r in choices if r['false']<=.0015*(labels==0).sum()]
    long=(viable or choices[-1:])[0]
    dev=list(rows(R/'dev.jsonl'));p=np.load(R/'12881/dev.npy')
    assert len(p)==len(dev)
    positives=np.array([bool(r['label']) for r in dev])
    choices2=[]
    for threshold in np.arange(3.6,15.1,1.):
        flagged=np.flatnonzero(p>=threshold)
        alarms={dev[j]['doc'] for j in flagged if dev[j]['source']=='background'}
        choices2.append(dict(cut=float(threshold),false=len(alarms),true=int(positives[flagged].sum())))
    par=next(r for r in choices2 if r['false']<=2)
    return dict(long=long,paragraph=par,curves=dict(long=choices,paragraph=choices2))
def build(candidate):
    if candidate not in (8,9,10,11):raise ValueError('Specify an approved research run')
    work=candidate>=10
    review=candidate==11
    previous=Path('model-v7');target=Path(f'model-v{candidate}');report=Path(f'reports-v{candidate}')
    if (target/'config.json').exists():raise FileExistsError('Use a new semantic version')
    cfg=read(previous/'config.json')
    impact=read(I/'training.json')
    assert impact['input']==file_hash(D/'impact-split.json')
    assert read(D/'impact-split.json')['rules']==file_hash(Path('text-view/src/permissions.rs'))
    assert file_hash(C/'relation-matched.json') and read(C/'relation-matched.json')['work']==False
    keys=C/('work-selection.json' if work else 'relation-selection.json')
    configs=read(keys)
    opt=max(configs,key=lambda t:t['score'])
    rel=opt['relation']
    pi=cfg['pi']['run']
    if work:
        decisions=read(C/('review-selection.json' if review else 'safety-selection.json'))
        pi=max(decisions,key=lambda n:decisions[n]['score'])
        cfg['pi']=dict(run=pi,layers=read(P/pi/'training.json')['config']['layers'],
            standalone=decisions[pi]['standalone']['cut'],skill=decisions[pi]['skill']['cut'])
    prof=profile(pi,previous)
    active=cfg['pi']
    active.update(long_skill=prof['long']['cut'],long_chars=768,skill=max(active['skill'],active['standalone']+.8))
    cfg['version']=f'0.2.1-alpha.{candidate-9}' if work else f'0.2.0-alpha.{candidate-2}'
    original=cfg['span']
    long={**original['long_document'],'unrelated':opt['settings']['unrelated'],'min_verifier':.42,'risk':.77}
    cfg['span']={**original,**opt,'long_document':long,'long_document_chars':768,
        'paragraph':dict(min_chars=512,cut=prof['paragraph']['cut']),'impact':impact['selected']['settings']}
    cfg['sha256']={k:v for k,v in cfg['sha256'].items() if not k.startswith('model-v7/')}
    target.mkdir(exist_ok=True);report.mkdir(exist_ok=True)
    for name,src in (('tagger',C/opt['run']/'tagger.safetensors'),('alignment',C/(rel+'.safetensors')),
                     ('pi',P/pi/'pi.safetensors'),('verifier',previous/'verifier.safetensors')):
        path=target/(name+'.safetensors')
        if name=='verifier':
            payload=load_file(str(src))
            payload.update({'impact.'+k:v for k,v in load_file(str(I/'impact.safetensors')).items()})
            save_file(payload,str(path))
        else:shutil.copyfile(src,path)
        cfg['sha256'][path.as_posix()]=file_hash(path)
    sources=[previous/'config.json',I/'training.json',I/'train.jsonl',I/'dev.jsonl',D/'impact-split.json',
        D/'safety-split.json',D/'safety-sources.json',C/'relation-matched.json',keys,P/pi/'training.json',
        P/pi/'dev-logits.jsonl',R/'12881/dev.npy',C/opt['run']/'training.json']
    if candidate>=9:
        cfg['encoding_policy']='words-v1'
        sources.extend([Path('text-view/src/main.rs'),Path('text-view/src/typography.rs')])
    if work:
        sources.extend([D/'work-pairs.json',D/'work-quality.json',C/'relation-work.json',
          C/'safety-selection.json',P/'pi-h/training.json',P/'pi-h/data.json',Path('.cache/safety/fit.json')])
    if review:
        sources.extend([D/'multilingual-sources.json',D/'review-sources.json',D/'multilingual-split.json',
            D/'review-split.json',C/'review-selection.json',P/'pi-i/training.json',P/'pi-i/data.json',Path('.cache/review/fit.json')])
    for f in sources:cfg['sha256'][f.as_posix()]=file_hash(f)
    save_data(target/'training.json',dict(parent=read(previous/'config.json')['version'],pi=read(P/pi/'training.json'),
        permissions=impact['selected'],mix=read(P/pi/'data.json'),scope=read(C/(rel+'.json')),policy=prof))
    for f in ('pi-split','extension-split','coverage-split','field-split'):
        shutil.copyfile(previous/(f+'.json') if (previous/(f+'.json')).exists() else Path('reports-v7')/(f+'.json'),report/(f+'.json'))
    save_data(report/'span-validation.json',configs)
    save_data(report/'review-validation.json',prof)
    save_data(target/'config.json',cfg)
    print(cfg['version'],active,rel,opt['run'],cfg['span']['settings'],prof['long'],prof['paragraph'],flush=True)
if __name__=='__main__':build(int(sys.argv[1]))
