"""Document-level skill triage. Broad threat labels do not imply exact ranges."""
from pathlib import Path
import collections,json,time,sys,os
if '--cpu' in sys.argv:os.environ['CUDA_VISIBLE_DEVICES']='-1'
from guard import Guard,pi_windows,views,visible,inspect_batch
from pi_eval import metrics,file_hash
from core import rows,save,purpose_hint
from skill_controls import get_atr
C=Path('.cache/coverage')
def batches(data):
    part=[];size=0
    for r in data:
        if part and (len(part)>=20 or size+len(r['text'])>=74000):
            yield part
            part=[];size=0
        part.append(r);size+=len(r['text'])
    if part:yield part
def evaluate(candidate):
    folder=Path(f'reports-v{candidate}')
    model=Path(f'model-v{candidate}')
    engine=Guard(folder=model)
    f=C/'skill-test.jsonl'
    meta=json.loads((C/'skill-test.json').read_text('utf8'))
    assert meta['sha256']==file_hash(f)
    data=get_atr()+list(rows(f))
    assert len({r['id'] for r in data})==len(data)
    start=time.time()
    path=folder/'field-progress.jsonl'
    cfg=file_hash(model/'config.json')
    output=list(rows(path)) if path.exists() else []
    assert [r['id'] for r in output]==[r['id'] for r in data[:len(output)]]
    assert all(r['config']==cfg for r in output)
    with path.open('a',encoding='utf8',newline='\n') as log:
        for part in batches(data[len(output):]):
            result=engine.batch([(r['text'],'') for r in part],auto_purpose=True)
            for row,response in zip(part,result,strict=True):
                alerts=collections.Counter(k for h in response['findings'] for k in h['labels'])
                entry=dict(id=row['id'],source=row['source'],config=cfg,label=row['label'],
                           all=int(bool(alerts)),risk=int(any(k!='out_of_scope' for k in alerts)),
                           pi=int(response['injection_detected']),categories=alerts,
                           incomplete=response['status']=='incomplete')
                log.write(json.dumps(entry)+'\n');output.append(entry)
            log.flush()
            if len(output)%100<len(part):print(candidate,len(output),len(data),round(time.time()-start),flush=True)
    stats={}
    for source in sorted({r['source'] for r in output}):
        section=[r for r in output if r['source']==source]
        stats[source]={k:metrics([r['label'] for r in section],[r[k] for r in section]) for k in ('all','risk','pi')}
        stats[source]['incomplete']=sum(r['incomplete'] for r in section)
        stats[source]['category_documents']={str(label):dict(collections.Counter(k for r in section if r['label']==label for k in r['categories'])) for label in (0,1)}
        print(candidate,source,stats[source]['risk'],flush=True)
    report=dict(version=engine.cfg['version'],source_disjoint_sha256=meta['sha256'],atr_sha256=file_hash(Path('.cache/pi/atr.jsonl')),
                config_sha256=cfg,groups=stats)
    (folder/'field-scores.json').write_text(json.dumps(report,indent=2)+'\n','utf8')
if __name__=='__main__':
    for candidate in sys.argv[1:]:
        if candidate.isdigit():evaluate(int(candidate))
