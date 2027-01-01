"""Measure only the independent permission classifier on complete held-out documents."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
from impact import *
from impact_data import file_hash,ROOT,META
from field_pairs import subset,compare,json,save,Path,truth
from safetensors.torch import load_file
import sys
def run():
    record=json.loads((ROOT/'training.json').read_text('utf8'))
    assert record['input']==file_hash(META)
    model=Impact()
    model.load_state_dict(load_file(str(ROOT/'impact.safetensors')))
    model.eval()
    data=list(subset('skillsbench_infile'))
    priority={p[k] for p in truth() for k in ('control','id')}
    data.sort(key=lambda t:t['id'] not in priority)
    results=[]
    for i in range(0,len(data),64):
        part=data[i:i+64]
        hits=assess([r['text'] for r in part],model,record['selected']['settings'])
        for r in part:
            spans=[(a,b,'risk_candidate','candidate') for a,b in hits.get(r['text'],[])]
            results.append(dict(id=r['id'],label=r['label'],spans=spans,incomplete=False))
    score=compare(results)[0]
    extra=sum(not r['label'] and bool(r['spans']) for r in results)
    print(score,'background',extra,flush=True)
    save(ROOT/'independent.jsonl',results)
    (ROOT/'independent.json').write_text(json.dumps(dict(**score,background_alerts=extra),indent=2)+'\n','utf8')
if __name__=='__main__':run()
