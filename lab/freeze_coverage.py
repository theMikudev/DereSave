"""Freeze the multilingual release candidate before any use of its tests."""
from pi_sources import file_hash
from pathlib import Path
import json,shutil
OLD=Path('model-v5')
DEST=Path('model-v6')
REPORT=Path('reports-v6')
C=Path('.cache/v3')
P=Path('.cache/pi')
def read(path):return json.loads(Path(path).read_text('utf8'))
def build():
    if (DEST/'config.json').exists():raise FileExistsError('Use a new semantic version')
    cfg=read(OLD/'config.json')
    cfg.update(version='0.2.0-alpha.4',typography='multiscript-v1')
    DEST.mkdir(exist_ok=True);REPORT.mkdir(exist_ok=True)
    candidates=read(C/'coverage-selection.json')
    selected=max(candidates,key=lambda k:candidates[k]['score'])
    q=candidates[selected]
    train=read(P/selected/'training.json')
    cfg['pi']=dict(run=selected,layers=train['config']['layers'],
           standalone=q['standalone']['cut'],skill=q['skill']['cut'])
    spans=read(C/'matched-selection.json')
    cfg['span']=max(spans,key=lambda e:e['score'])
    run=cfg['span']['run']
    cfg['sha256']={k:v for k,v in cfg['sha256'].items() if not k.startswith('model-v5/')}
    for name in ('tagger','alignment','verifier','pi'):
        wt=name+'.safetensors'
        src=(P/selected if name=='pi' else C/run/'combined-matched')/wt
        path=DEST/wt
        shutil.copyfile(src,path)
        cfg['sha256'][path.as_posix()]=file_hash(path)
    for p in (OLD/'config.json',C/'coverage-selection.json',P/selected/'training.json',
              C/'matched-selection.json',C/'align-matched.json',C/run/'training.json',
              Path('dataset/translation-quality.json'),Path('dataset/matched-splits.json'),
              Path('dataset/coverage-sources.json'),Path('dataset/coverage-split.json'),
              Path('dataset/extension-sources.json'),Path('.cache/coverage/train.jsonl'),
              Path('.cache/matched/train.jsonl'),Path('.cache/coverage/dev.jsonl'),Path('.cache/matched/dev.jsonl')):
        cfg['sha256'][p.as_posix()]=file_hash(p)
    for src,name in [(C/'coverage-selection.json','pi-validation'),(P/'split.json','pi-split'),
                   (C/'matched-selection.json','span-validation'),(Path('.cache/extend/split.json'),'extension-split'),
                   (Path('.cache/coverage/split.json'),'coverage-split')]:
        shutil.copyfile(src,REPORT/(name+'.json'))
    (DEST/'training.json').write_text(json.dumps(dict(parent=read(OLD/'config.json')['version'],pi=train,
        mix=read(P/selected/'data.json') if (P/selected/'data.json').is_file() else None,
        tagger=read(C/run/'training.json'),match=read(C/'align-matched.json'),candidates=candidates),indent=2)+'\n','utf8')
    (DEST/'config.json').write_text(json.dumps(cfg,indent=2)+'\n','utf8')
    print(cfg['version'],cfg['pi'],cfg['span']['run'],cfg['span']['settings'])
if __name__=='__main__':build()
