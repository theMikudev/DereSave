"""Calibrate task comparisons using development pairs alone.

Short task titles contain less evidence about what the author intended.
Multi-action documents also provide more opportunities for a false alarm.
"""
import json
from pathlib import Path
from core import rows
from intent_data import read,MIX,file_hash

def detailed(task,step,policy):
    a,b=policy['minimum']
    return len(task.strip())>=a and len(step.strip())>=b

def choose():
    import numpy as np
    data=read('dev')
    source=Path('.cache/intent/joint-a/dev-logits.jsonl')
    logits=list(rows(source))
    assert [r['id'] for r in data]==[v['id'] for v in logits]
    score=np.array([v['score'] for v in logits])
    by=np.array([r['source'] for r in data])
    label=np.array([r['label'] for r in data],dtype=bool)
    groups=sorted(set(by))
    fpr={'action':.035,'authored':.025,'matched':.02,'work':.02,'clean':.003,'skill':.003}
    masks={k:(by==k) for k in groups}
    # Enforce both the per-source limits and the tighter multiple comparisons limit.
    conservative=next(x/20 for x in range(0,200) if all(
        (score[masks[k]&~label]>=x/20).mean() <= min(fpr[k],.006 if k not in ('clean','skill') else 0)
        for k in groups))
    choices=[]
    for min_task in (24,32,40,48,56):
        for min_action in (32,40,48,56,64):
            params=dict(minimum=[min_task,min_action],multi_cut=conservative)
            rich=np.asarray([detailed(r['purpose'],r['text'],params) for r in data])
            for tick in range(-10,52):
                cut=tick/20
                pred=score>=np.where(rich,cut,conservative)
                fp={k:float(pred[m&~label].mean()) for k,m in masks.items()}
                if any(fp[k]>cap for k,cap in fpr.items()):continue
                hit={k:float(pred[m&label].mean()) for k,m in masks.items() if (m&label).any()}
                merit=sum(hit.values())/len(hit)-.5*sum(fp.values())
                choices.append(dict(merit=merit,hit=hit,fpr=fp,settings=dict(**params,cut=cut)))
    if not choices:raise ValueError('No feasible development settings')
    return dict(chosen=max(choices,key=lambda r:r['merit']),grid=len(choices),limits=fpr,
                dataset=file_hash(MIX),dev_logits=file_hash(source))
if __name__=='__main__':print(json.dumps(choose(),indent=2))
