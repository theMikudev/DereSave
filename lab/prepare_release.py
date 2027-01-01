"""Freeze a reviewed candidate or admit its verified private archive to the public API catalogue.

Run from the repository root. No process runs in the background. Nothing here deploys a
website, uploads a weight, changes the private default, or accepts an unversioned build.
"""
import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
import catalog
from catalog import ROOT, INTERNAL, STABLE
sys.path.insert(0,str(ROOT/'hosting'))
from publish import bundle
from storage import fingerprint, sha, DEFAULT_ID

BASE=ROOT/'releases'
REPORTS=('cpu.json','span-metrics.json','pi-metrics.json','infile.json','safety.json','transfer.json',
         'test-languages.json','external.json','field-scores.json','work-languages.json','multilingual.json','review.json',
         'intent.json','references.json','context-check.json','mixed-context.json','rules-contrast.json')
def load(p):return json.loads(p.read_bytes())
def write(p,obj):
    p.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf8',newline='\n')
def public_config(source,version,folder,weights):
    cfg={k:v for k,v in source.items() if k in ('model','labels','encoder','revision','typography','encoding_policy','span','pi')}
    cfg.update(version=version,channel='public')
    cfg['span']={k:v for k,v in cfg['span'].items() if k not in ('validation','score','run','relation','work')}
    cfg['pi']={k:v for k,v in cfg['pi'].items() if k!='run'}
    cfg['sha256']={(folder/f.name).relative_to(ROOT).as_posix():sha(f) for f in weights}
    cfg['sha256'].update({k:v for k,v in source['sha256'].items() if k.startswith('.cache/encoder/')})
    return cfg

def freeze(candidate,version):
    if candidate not in INTERNAL or not candidate.startswith(('0.2.','0.3.')):raise ValueError('Specify a reviewed internal Yandere run')
    folder=BASE/version
    if folder.exists():raise FileExistsError('Release already exists. Never change published weights.')
    model,reports=[ROOT/p for p in INTERNAL[candidate]]
    cfg=load(model/'config.json')
    if cfg['version']!=candidate or cfg['channel']!='internal':raise ValueError('Wrong source')
    # The independent audit rebuilds the published counts from decisions before promotion.
    from quality_audit import audit
    audited=audit(candidate,model.relative_to(ROOT),reports.relative_to(ROOT))
    card=load(reports/'infile.json')
    if 'full' not in card or audited['infile']!=card['full']['all']['n']:
        raise ValueError('Complete the whole-file evaluation')
    if not all((reports/r).is_file() for r in REPORTS):raise ValueError('Missing report')
    source,inputs=bundle(model)
    with tempfile.TemporaryDirectory(dir=BASE,prefix='.freeze-') as tmp:
        stage=Path(tmp)/'candidate'
        target=stage/'model'
        target.mkdir(parents=True)
        (stage/'reports').mkdir()
        weights=[f for k,f in inputs.items() if k.startswith('model/') and f.suffix=='.safetensors']
        if len(weights)!=4:raise ValueError('Unexpected weight set')
        for f in weights:shutil.copyfile(f,target/f.name)
        write(target/'config.json',public_config(cfg,version,folder/'model',weights))
        for name in REPORTS:shutil.copyfile(reports/name,stage/'reports'/name)
        manifest,_=bundle(target)
        for k,m in manifest['files'].items():
            if k!='model/config.json' and source['files'][k]!=m:raise ValueError('Weight changed')
        write(stage/'manifest.json',manifest)
        write(stage/'provenance.json',dict(candidate=candidate,config=sha(model/'config.json'),
               fingerprint=fingerprint(manifest),reports={r:sha(reports/r) for r in REPORTS},audit=audited))
        stage.rename(folder)
    print('Frozen locally',version,candidate,fingerprint(manifest))

def approve(version):
    folder=BASE/version
    record=load(folder/'manifest.json')
    key=fingerprint(record)
    if record!=bundle(folder/'model')[0]:raise ValueError('Release changed')
    if load(folder/'provenance.json')['fingerprint']!=key:raise ValueError('Fingerprint changed')
    receipt=load(ROOT/'.cache/bucket-verified'/('verified-'+version+'.json'))
    if receipt!=dict(bucket=DEFAULT_ID,model='yandere',version=version,fingerprint=key):
        raise ValueError('Run hosted archive verification before approval')
    approved={**catalog.RELEASES,version:f'releases/{version}/reports'}
    catalog.RELEASES=approved
    catalog.compile_rows(approved,'public')
    catalog.public_index()
    index=BASE/'approved.json'
    pending=BASE/'approved.next'
    write(pending,sorted(approved,key=lambda v:tuple(map(int,v.split('.')))))
    os.replace(pending,index)
    catalog.RELEASES=catalog.released_versions()
    catalog.build()
    print('Approved for next site deployment',version,'Public versions',list(catalog.RELEASES))

if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('version')
    choice=args.add_mutually_exclusive_group(required=True)
    choice.add_argument('--candidate')
    choice.add_argument('--approve',action='store_true')
    a=args.parse_args()
    if not STABLE.fullmatch(a.version) or len(a.version)>60:args.error('Expected a stable semantic version')
    if not __debug__ or Path.cwd()!=ROOT:args.error('Run with assertions enabled from the repository root')
    if a.approve:approve(a.version)
    else:freeze(a.candidate,a.version)
