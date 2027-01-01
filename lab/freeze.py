"""Freeze a new internal candidate from validation only. Never replace prior versions."""
import json,shutil
from pathlib import Path
from pi_sources import file_hash
from core import LABELS
M=Path('model-v3')
R=Path('reports-v3')
C=Path('.cache/v3')
P=Path('.cache/pi')
VERSION='0.2.0-alpha.1'

def freeze():
    if (M/'config.json').exists():raise FileExistsError('Candidate already frozen. Use a new version.')
    M.mkdir(exist_ok=True)
    R.mkdir(exist_ok=True)
    # The adapted model gives fewer extra alerts on both novel text and documentation.
    span_run='span-c'
    folder=C/span_run/'combined'
    settings=json.loads((folder/'settings.json').read_text('utf8'))
    settings['long_document']={'action':1.1,'min_action':.6}
    pi=json.loads((P/'operating-points.json').read_text('utf8'))
    run=pi['quality']['run']
    if pi['domain']['run']!=run:raise ValueError('Detector needs separate domain evaluation')
    cfg=json.loads((P/run/'training.json').read_text('utf8'))['config']
    for name in ('tagger','alignment','verifier'):
        shutil.copyfile(folder/(name+'.safetensors'),M/(name+'.safetensors'))
    shutil.copyfile(P/run/'pi.safetensors',M/'pi.safetensors')
    old=json.loads(Path('model/config.json').read_text('utf8'))
    report=dict(model='yandere',version=VERSION,channel='internal',labels=LABELS+['prompt_injection'],
                encoder=old['encoder'],revision=old['revision'],span=settings,
                pi=dict(run=run,layers=cfg['layers'],standalone=pi['quality']['cut'],skill=pi['domain']['cut']))
    files=[*M.glob('*.safetensors'),Path('.cache/encoder/model.safetensors'),Path('.cache/encoder/tokenizer.json'),
           Path('model/yandere.safetensors'),Path('dataset/pi-sources.json'),P/'split.json',P/'train.jsonl',P/'dev.jsonl']
    files+=list(Path('dataset').glob('tags*.jsonl'))+list(Path('dataset').glob('alignment-*.jsonl'))
    files+=[Path('dataset/train.jsonl'),Path('dataset/dev.jsonl'),Path('.cache/weak.jsonl'),P/'formats-train.jsonl']
    report['sha256']={f.as_posix():file_hash(f) for f in files}
    training=dict(align=json.loads((C/'align-training.json').read_text('utf8')),verify=json.loads((C/'verify-adapt.json').read_text('utf8')),
                  span={name:json.loads((C/name/'training.json').read_text('utf8')) for name in ('span-a','span-b','span-c')},
                  pi={name:json.loads((P/name/'training.json').read_text('utf8')) for name in ('pi-a','pi-b','pi-c')})
    (M/'training.json').write_text(json.dumps(training,indent=2),'utf8')
    for src,name in [(P/'split.json','pi-split.json'),(P/'operating-points.json','pi-validation.json'),(C/'before-pi.json','before-pi.json')]:
        shutil.copyfile(src,R/name)
    (M/'config.json').write_text(json.dumps(report,indent=2)+'\n','utf8')
    print(VERSION,span_run,report['pi'],file_hash(M/'config.json'))
if __name__=='__main__':freeze()
