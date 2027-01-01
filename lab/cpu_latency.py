"""Warm single-file CPU time, including preprocessing, for full held-out skill files."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
os.environ['TOKENIZERS_PARALLELISM']='false'
from encoder import *
from scorecards import legacy_models,legacy_classify
from guard import Guard
import math,statistics,random,platform,gc,sys

def cpu_suite():
    dataset=sorted(rows('.cache/field.jsonl'),key=lambda x:len(x['text']))
    picked=[dataset[int((i+.5)*len(dataset)/40)] for i in range(40)]
    assert len({d['id'] for d in picked})==40
    warm=[d for d in dataset if d not in picked][4:7]
    random.Random(910).shuffle(picked)
    return warm,picked

def historical(doc,vec,model,i):
    text=doc['text']
    purpose=purpose_hint(text)
    goal=vec.embed([purpose]) if purpose else torch.zeros(1,384)
    u=list(units(text))
    results=[]
    for j in range(0,len(u),96):
        part=u[j:j+96]
        xs=vec.embed([s for a,b,s in part])
        labels=legacy_classify(model,i,xs,goal.expand(len(xs),-1))
        for (a,b,_),k in zip(part,labels):
            if k:results.append((a,b,k))
    return len(results)

def run(index):
    from pathlib import Path
    assert device=='cpu' and not torch.cuda.is_available()
    torch.set_num_threads(3)
    if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
    warm,tests=cpu_suite()
    folder=Path('reports' if index==0 else f'reports-v{index+1}')
    if index<2:
        vec=Vectorizer()
        model=legacy_models()[index]
        measure=lambda doc:historical(doc,vec,model,index)
    else:
        engine=Guard(folder=Path('model-v'+str(index+1)))
        measure=lambda doc:len(engine.scan(doc['text'])['findings'])
    with torch.inference_mode():
        for doc in warm:measure(doc)
        results=[]
        for i,doc in enumerate(tests):
            start=time.perf_counter_ns()
            measure(doc)
            ms=(time.perf_counter_ns()-start)/1e6
            results.append(dict(id=doc['id'],characters=len(doc['text']),ms=round(ms,4)))
            if i%5==4:
                with Path('.cache/v3/cpu.log').open('a',encoding='utf8') as f:f.write(f'{folder} {i+1}/40, {ms:.0f} ms\n')
    values=[r['ms'] for r in results]
    info=dict(device=device,cpu='AMD Ryzen 5 5500',platform=platform.platform(),torch=torch.__version__,
              threads=torch.get_num_threads(),interop_threads=torch.get_num_interop_threads(),
              documents=len(results),warmup=len(warm),p50_ms=statistics.median(values),
              p95_ms=sorted(values)[math.ceil(.95*len(values))-1],
              min_chars=min(x['characters'] for x in results),max_chars=max(x['characters'] for x in results),
              median_chars=statistics.median(x['characters'] for x in results))
    print(folder,info,flush=True)
    (folder/'cpu.json').write_text(json.dumps(dict(**info,measurements=results),indent=2),'utf8')
if __name__=='__main__':
    for i in map(int,sys.argv[1:] or [0,1,2]):
        run(i)
        gc.collect()
