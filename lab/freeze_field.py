"""Freeze a contextual model using development-only selection. Do not copy any held-out texts."""
from core import Path,json
from pi_sources import file_hash
from safetensors.torch import load_file,save_file
import shutil
PREVIOUS=Path('model-v6')
C=Path('.cache/paragraph')
P=Path('.cache/pi')
R=Path('reports-v7')
DEST=Path('model-v7')
def read(path):return json.loads(Path(path).read_text('utf8'))
def build():
    if (DEST/'config.json').exists():raise FileExistsError('Use a new semantic version')
    comparison=Path('.cache/v3/field-selection.json')
    records=read(comparison)
    best=max(records,key=lambda k:records[k]['score'])
    q=records[best]
    train=read(P/best/'training.json')
    seed=C/'12881'
    paragraphs=read(seed/'training.json')
    guard=read(C/'long-settings.json')
    assert guard['parent']==file_hash(PREVIOUS/'config.json')
    assert paragraphs['split_sha256']==file_hash(Path('dataset/paragraph-split.json'))
    cfg=read(PREVIOUS/'config.json')
    cfg.update(version='0.2.0-alpha.5')
    cfg['labels'].append('risk_candidate')
    cfg['pi']=dict(run=best,layers=train['config']['layers'],
           standalone=q['standalone']['cut'],skill=q['skill']['cut'])
    cfg['span'].update(long_document_v2=True,auto_purpose_chars=768,
        long_document=guard['best']['settings'],paragraph=dict(min_chars=512,cut=paragraphs['best']['cut']))
    cfg['sha256']={k:v for k,v in cfg['sha256'].items() if not k.startswith('model-v6/')}
    DEST.mkdir(exist_ok=True);R.mkdir(exist_ok=True)
    for name in ('tagger','alignment','verifier','pi'):
        wt=name+'.safetensors'
        src=(P/best if name=='pi' else PREVIOUS)/wt
        path=DEST/wt
        if name=='verifier':
            payload=load_file(str(src))
            payload.update({'paragraph.'+k:v for k,v in load_file(str(seed/'paragraph.safetensors')).items()})
            save_file(payload,str(path))
        else:shutil.copyfile(src,path)
        cfg['sha256'][path.as_posix()]=file_hash(path)
    for p in (PREVIOUS/'config.json',comparison,P/best/'training.json',P/'pi-g/training.json',
              C/'long-settings.json',seed/'training.json',Path('dataset/paragraph-split.json'),
              Path('dataset/field-sources.json'),Path('dataset/field-split.json'),C/'train.jsonl',C/'dev.jsonl',
              Path('.cache/skills/fit-9218.json'),Path('.cache/skills/fit-9218.jsonl')):
        cfg['sha256'][p.as_posix()]=file_hash(p)
    for src,name in [(comparison,'pi-validation'),(P/'split.json','pi-split'),
             (Path('.cache/extend/split.json'),'extension-split'),(Path('.cache/coverage/split.json'),'coverage-split'),
             (Path('dataset/field-split.json'),'field-split'),(C/'long-settings.json','span-validation')]:
        shutil.copyfile(src,R/(name+'.json'))
    (DEST/'training.json').write_text(json.dumps(dict(parent=read(PREVIOUS/'config.json')['version'],pi=train,
        mix=read(P/best/'data.json'),paragraph=paragraphs,span_policy=guard,candidates=records),indent=2)+'\n','utf8')
    (DEST/'config.json').write_text(json.dumps(cfg,indent=2)+'\n','utf8')
    print(cfg['version'],cfg['pi'],cfg['span']['run'],cfg['span']['long_document'],cfg['span']['paragraph'])
if __name__=='__main__':build()
