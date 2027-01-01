"""Numerical permission evidence for training and development only. No raw text exported."""
from core import rows,save,Path,json,D
from text_views import effect_batch
from pi_sources import file_hash
from collections import Counter
import itertools,time
ROOT=Path('.cache/impact')
META=D/'impact-split.json'
def examples(part):
    assert part in ('train','dev')
    file='train' if part=='train' else 'validation'
    parent=Path('.cache/skills')
    source=parent/(file+'.jsonl')
    if file_hash(source)!=json.loads((parent/'split.json').read_text('utf8'))['files'][file]:raise ValueError()
    for r in rows(source):
        if r['origin']=='geekyrakshit':continue
        yield dict(id=r['id'],text=r['text'],origin=r['origin'],label=r['label'])
    for row in rows('.cache/pi/formats-'+part+'.jsonl'):
        yield dict(id=row['id'],text=row['text'],origin='format',label=0)
    for i,r in enumerate(rows(D/('tags-dev.jsonl' if part=='dev' else 'tags-adapt.jsonl'))):
        k=max([x[2] for x in r['spans'] if x[2] in (1,2,3,4)]+[0])
        yield dict(id='tag/'+part+'/'+str(i),text=r['text'],origin='authored',label=int(bool(k)))
    from safety_split import subset
    for r in subset(part):
        if r['source'] in ('nv','privacy'):yield dict(id=r['id'],text=r['text'],origin=r['source'],label=r['label'])
def build():
    ROOT.mkdir(parents=True,exist_ok=True)
    metadata={'rules':file_hash(Path('text-view/src/permissions.rs'))}
    for part in ('train','dev'):
        source=iter(examples(part));events=[];coverage=Counter();total=Counter();start=time.time()
        while batch:=list(itertools.islice(source,256)):
            results=effect_batch([r['text'] for r in batch])
            for row,items in zip(batch,results,strict=True):
                key=row['origin']+'.'+str(row['label']);total[key]+=1
                if items:
                    coverage[key]+=1
                    events.append(dict(id=row['id'],origin=row['origin'],label=row['label'],items=items))
            if sum(total.values())%4096==0:print(part,sum(total.values()),len(events),round(time.time()-start),flush=True)
        path=ROOT/(part+'.jsonl')
        save(path,events)
        meta=metadata[part]=dict(counts=total,matched=coverage,sha256=file_hash(path))
        print(part,{k:(coverage[k],v) for k,v in total.items()},flush=True)
    META.write_text(json.dumps(metadata,indent=2)+'\n','utf8')
if __name__=='__main__':build()
