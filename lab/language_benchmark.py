"""Matched purpose comparisons for every archived version. Source text stays offline."""
import json,sys,collections,gc,time,os
from pathlib import Path
if '--cpu' in sys.argv:os.environ['CUDA_VISIBLE_DEVICES']='-1'
from core import rows,save,INTERNAL
from scorecards import score,legacy_models,legacy_predictions
from guard import Guard
from encoder import Vectorizer
from pi_sources import file_hash
from matched import MATCH
from typography_check import STYLES,neutral
from text_views import inspect_batch,views

def predict(net,data):
    results=[]
    for i in range(0,len(data),160):
        part=data[i:i+160]
        responses=net.batch([(r['text'],r['purpose']) for r in part])
        for r,result in zip(part,responses,strict=True):
            guess=[(f['start'],f['end'],lab) for f in result['findings'] for lab in f['labels']]
            results.append((guess,result['status']=='incomplete'))
    return results

def summarize(data,items):
    selections=collections.defaultdict(list)
    for i,r in enumerate(data):
        selections[r['language']].append(i)
    def brief(ids):
        selected=[data[i] for i in ids]
        guesses=[items[i][0] for i in ids]
        s=score(selected,guesses)
        correct=[set(map(tuple,g))=={(f['start'],f['end'],f['label']) for f in r['findings']} and not items[i][1]
                 for i,r,g in zip(ids,selected,guesses)]
        assert all(not a['findings'] and b['findings'] and a['topic']==b['topic'] for a,b in zip(selected[::2],selected[1::2]))
        return {k:s[k] for k in ('documents','tp','fp','fn','f1','partial_f1','clean_docs','false_alarm_docs','fpr','recall')}|dict(
                    incomplete=sum(items[i][1] for i in ids),both=sum(x and y for x,y in zip(correct[::2],correct[1::2])))
    return dict(total=brief(list(range(len(data)))),by_language={k:brief(ids) for k,ids in selections.items()})
def retain(folder,version,part,data,items):
    result=summarize(data,items)
    print(version,part,result['total'],flush=True)
    target=Path(folder)
    (target/(part+'-languages.json')).write_text(json.dumps(dict(**result,version=version,
            dataset=file_hash(MATCH/('skills-'+part+'.jsonl'))),indent=2)+'\n','utf8')
    save(target/(part+'-languages.jsonl'),[dict(id=r['id'],pred=p,incomplete=inc) for r,(p,inc) in zip(data,items,strict=True)])
def evaluate(versions):
    parts={}
    approved=json.loads(Path('dataset/matched-splits.json').read_text('utf8'))
    for part in ('test','exploratory'):
        f=MATCH/('skills-'+part+'.jsonl')
        if file_hash(f)!=approved['counts'][part]['sha256']:raise ValueError('Input changed')
        parts[part]=list(rows(f))
    if 1 in versions or 2 in versions:
        vec=Vectorizer()
        for part,rows_here in parts.items():
            for i,g in enumerate(legacy_predictions(vec,legacy_models(),rows_here)):
                name=('0.1.0-alpha.1','0.1.0-alpha.2')[i]
                retain(INTERNAL[name][1],name,part,rows_here,[(x[0],False) for x in g])
        del vec;gc.collect()
    for i in versions:
        if i<3:continue
        net=Guard(Path(f'model-v{i}'))
        for part,data in parts.items():
            retain(f'reports-v{i}',net.cfg['version'],part,data,predict(net,data))
        del net;gc.collect()
if __name__=='__main__':evaluate([int(x) for x in sys.argv[1:] if x.isdigit()])
