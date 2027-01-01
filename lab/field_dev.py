from skill_model import *
from collections import Counter
import sys
C=Path('.cache/v3')
def collect(run):
    model=C/run/'combined'
    meta=json.loads((model/'settings.json').read_text('utf8'))
    net=SkillModel(model,meta)
    docs=list(rows('.cache/pi/formats-dev.jsonl'))
    snippets=[list(chunks(r['text'])) for r in docs]
    lookup={}
    pairs=sorted({(s,purpose_hint(d['text'])) for d,query in zip(docs,snippets) for a,b,s in query})
    print('unique',len(pairs),flush=True)
    for i in range(0,len(pairs),1024):
        subset=pairs[i:i+1024]
        values=net.features(subset)
        lookup.update(zip(subset,values))
    data=[dict(id=d['id'],clauses=[dict(start=a,end=b,features=lookup[s,purpose_hint(d['text'])]) for a,b,s in query]) for d,query in zip(docs,snippets)]
    save(model/'domain-dev.jsonl',data)
    for purpose in (False,True):
        counts=[Counter(k for item in d['clauses'] for a,b,k in decide(item['features'],purpose,meta['settings'])) for d in data]
        print('with purpose',purpose,'flagged',sum(bool(x) for x in counts),'of',len(data),'by class',sum(counts,Counter()),flush=True)
if __name__=='__main__':collect(sys.argv[1])
