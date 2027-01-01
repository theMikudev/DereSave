"""Verify CPU grouping equivalence using only development controls."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
from guard import Guard,device
from core import rows,Path,json
import time,statistics
assert device=='cpu'
dev=sorted(rows('.cache/pi/formats-dev.jsonl'),key=lambda r:len(r['text']))
sample=[dev[int((i+.5)*len(dev)/9)] for i in range(9)]
short=list(rows('dataset/dev.jsonl'))[::10]
engine=Guard()
engine.scan('Check the title.')
def mode(grouped):
    engine.skill.cfg['grouped_cpu']=grouped
result=[]
for index,doc in enumerate(sample):
    tests={}
    for grouped in ([False,True] if index%2==0 else [True,False]):
        mode(grouped)
        start=time.perf_counter()
        ans=engine.scan(doc['text'])
        tests[grouped]=(ans,time.perf_counter()-start)
    assert tests[False][0]==tests[True][0]
    result.append(dict(chars=len(doc['text']),old=tests[False][1],new=tests[True][1]))
    print(result[-1],flush=True)
mode(False)
old=engine.skill.predict_many(short)
mode(True)
new=engine.skill.predict_many(short)
assert old==new
out=dict(short_equivalent=len(old),results=result,ratio=sum(r['new'] for r in result)/sum(r['old'] for r in result))
Path('.cache/v3/cpu-grouping.json').write_text(json.dumps(out,indent=2),'utf8')
print('elapsed ratio',out['ratio'])
