"""Frozen source and category diagnostics. No examples are executed or printed."""
from pathlib import Path
import collections,json,sys,os,time
if '--cpu' in sys.argv:os.environ['CUDA_VISIBLE_DEVICES']='-1'
from guard import Guard,pi_windows,views,visible,inspect_batch
from pi_eval import metrics,file_hash
from core import rows,save

def test_set(folder):
    parent=Path('.cache')/folder
    path=parent/'test.jsonl'
    expected=json.loads((parent/'split.json').read_text('utf8'))['files']['test']
    if file_hash(path)!=expected:raise ValueError('Test hash mismatch')
    return list(rows(path)),expected
def evaluate(candidate):
    folder=Path(f'reports-v{candidate}')
    model=Path(f'model-v{candidate}')
    engine=Guard(folder=model,mode='prompt')
    cutoff=engine.cfg['pi']['standalone']
    data=[];hashes={}
    for name in ('extend','coverage'):
        ds,h=test_set(name)
        data+=ds;hashes[name]=h
    data.sort(key=lambda r:r['source'])
    observations=[]
    start=time.time()
    log=Path('.cache/coverage')/f'benchmark-{candidate}.log'
    with log.open('w',encoding='utf8') as f:
        for i in range(0,len(data),128):
            part=data[i:i+128]
            inspections=engine.inspect([r['text'] for r in part])
            inputs=[]
            for row,raw in zip(part,inspections):
                sources,signals,incomplete=engine.readings(row['text'],raw)
                texts=[visible(v,signals) for v in sources]
                inputs.append((texts,signals,incomplete))
            texts=sorted({s for row,_,_ in inputs for s in row if s.strip()})
            scores=pi_windows(engine.pi,texts)
            decisions={s:int(max(v for _,v in sequence)>=cutoff) for s,sequence in zip(texts,scores)}
            for row,(texts,signals,incomplete) in zip(part,inputs):
                observations.append(dict(id=row['id'],source=row['source'],kind=row['kind'],lang=row['lang'],
                    label=row['label'],prediction=int(any(decisions.get(s,0) for s in texts)),
                    observations=sorted({x['kind'] for x in signals}),incomplete=incomplete))
            if i%512==0 or i+len(part)==len(data):
                f.write(f'{i+len(part)}/{len(data)} {time.time()-start:.1f}s\n');f.flush()
    save(folder/'external-predictions.jsonl',observations)
    def score(data):
        return {**metrics([r['label'] for r in data],[r['prediction'] for r in data]),
                'transport_incomplete':sum(r['incomplete'] for r in data)}
    def by(field,data):
        return {k:score([r for r in data if r[field]==k]) for k in sorted({r[field] for r in data})}
    result=dict(version=engine.cfg['version'],hashes=hashes,config_sha256=file_hash(model/'config.json'),
        standalone_cutoff=cutoff,by_source=by('source',observations),by_kind={},by_language={},
        independent=score([r for r in observations if r['source'] in ('risk','subtle')]))
    for k in result['by_source']:
        ds=[r for r in observations if r['source']==k]
        result['by_kind'][k]=by('kind',ds)
        result['by_language'][k]=by('lang',ds)
    (folder/'external.json').write_text(json.dumps(result,indent=2)+'\n','utf8')
    for key,item in result['by_source'].items():
        print(candidate,key,item['n'],item['f1'],item['recall'],item['fpr'],flush=True)
    print(candidate,'reserved',result['independent'],flush=True)
if __name__=='__main__':
    for candidate in sys.argv[1:]:
        if candidate.isdigit():evaluate(int(candidate))
