"""Freeze a high-precision operating point based only on validation partitions."""
import json,shutil,itertools
from pathlib import Path
from pi_sources import file_hash
from tune import evaluate
from core import rows
OLD=Path('model-v3')
DEST=Path('model-v5')
REPORT=Path('reports-v5')
C=Path('.cache/v3')
P=Path('.cache/pi')

def refine():
    if (DEST/'config.json').exists():raise FileExistsError('Previous freeze exists')
    cfg=json.loads((OLD/'config.json').read_text('utf8'))
    cfg['version']='0.2.0-alpha.3'
    DEST.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    devs=json.loads((C/'extended-selection.json').read_text('utf8'))
    selected=max(devs,key=lambda r:devs[r]['score'])
    q=devs[selected]
    train=json.loads((P/selected/'training.json').read_text('utf8'))
    cfg['pi']=dict(run=selected,layers=train['config']['layers'],
                   standalone=q['standalone']['cut'],skill=q['skill']['cut'])
    rows_dev=list(rows(C/'span-c/tune.jsonl'))
    dev={n:[x for x in rows_dev if x['group']==n] for n in ('synthetic','novel','alignment')}
    prev=cfg['span']['settings']
    def objective(settings):
        a,b=[evaluate(dev[k],settings,[5]) for k in ('alignment','synthetic')]
        # Short documents often contain several ordinary steps. Limit single-step
        # FPR on new topics before maximizing coverage of genuine task changes.
        return (a['fpr']<=.08,.65*a['recall']+.25*b['f1']-.60*a['fpr'])
    options=({**prev,'unrelated':c/100,'action':a,'min_action':m} for c,a,m in itertools.product(
               range(51,94),(.25,.55,.72,.92,1.1),(.3,.5,.75)))
    best=max(options,key=objective)
    summary={k:evaluate(group,best,[1,2,3,4,5]) for k,group in dev.items()}
    for key in ('synthetic','alignment'):
        summary[key+'_scope']=evaluate(dev[key],best,[5])
        summary[key+'_risk']=evaluate(dev[key],best,[1,2,3,4])
    cpu=json.loads((C/'cpu-grouping.json').read_text('utf8'))
    assert cpu['short_equivalent']>=400 and cpu['ratio']<.90
    cfg['span'].update(grouped_cpu=True,settings=best,validation=summary,score=objective(best)[1])
    cfg['sha256']={k:v for k,v in cfg['sha256'].items() if not k.startswith('model-v3/')}
    for name in ('tagger','alignment','verifier','pi'):
        wt=name+'.safetensors'
        src=(P/selected if name=='pi' else OLD)/wt
        path=DEST/wt
        shutil.copyfile(src,path)
        cfg['sha256'][path.as_posix()]=file_hash(path)
    for p in (OLD/'config.json',C/'extended-selection.json',P/selected/'training.json',P/'formats-dev.jsonl',Path('.cache/extend/split.json'),C/'cpu-grouping.json'):
        cfg['sha256'][p.as_posix()]=file_hash(p)
    (DEST/'training.json').write_text(json.dumps(dict(parent='0.2.0-alpha.1',pi=train,validation=devs),indent=2),'utf8')
    shutil.copyfile(C/'extended-selection.json',REPORT/'pi-validation.json')
    shutil.copyfile(P/'split.json',REPORT/'pi-split.json')
    shutil.copyfile('.cache/extend/split.json',REPORT/'extension-split.json')
    (DEST/'config.json').write_text(json.dumps(cfg,indent=2)+'\n','utf8')
    print(cfg['version'],cfg['pi'],best,summary['alignment_scope'])
if __name__=='__main__':refine()
