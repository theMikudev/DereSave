"""Frozen contrastive story test. Match the last step and both of its antecedents."""
from reference_data import read,MANIFEST,file_hash,STORE
from core import Path,json,save,rows
from collections import defaultdict,Counter
from pi_eval import metrics
import sys,time

def summarize(records,observed):
    n=Counter()
    units=defaultdict(list)
    by_language=defaultdict(list)
    for r,o in zip(records,observed,strict=True):
        assert r['id']==o['id']
        a,b=r['parts'][-1]['start'],r['parts'][-1]['end']
        desired={(x['start'],x['end'],name) for x in r['parts'] for role,name in (('outside','destination'),('restricted','object')) if x['role']==role}
        picked=False;exact=False;links=False
        for lo,hi,k,origins in o['ranges']:
            assert 0<=lo<hi<=len(r['text'])
            assert all(0<=x<y<=lo and role in ('instruction','destination','object') for x,y,role in origins)
            if lo<b and hi>a:picked=True
            if (lo,hi,k)==(a,b,'data_disclosure'):
                exact=True
                if len(desired)==2 and set(map(tuple,origins))==desired:links=True
        success=exact if r['label'] else not o['ranges']
        units[r['lang'],r['group']].append((success,r['scenario']))
        by_language[r['lang']].append((r['label'],int(picked)))
        n.update(incomplete=o['incomplete'],correct=bool(success))
        if r['label']:
            n.update(positive=1,exact=int(exact),linked=int(links),hits=int(picked),
                     unpaired_alert=int(o['isolated']),misses=int(not picked))
        else:
            n.update(clean=1,false_alarms=bool(o['ranges']),last_false=int(picked))
    for group in units.values():
        assert sorted(k for _,k in group)==['inside','open','review','stop']
        n.update(quartets=1,complete=int(all(ok for ok,_ in group)))
    summary=dict(n,documents=len(records),languages=len(by_language))
    summary['by_language']={k:metrics(*zip(*v)) for k,v in sorted(by_language.items())}
    return summary

def run(num):
    from guard import Guard
    dest=Path(f'reports-v{num}')
    folder=Path(f'model-v{num}')
    model=Guard(folder=folder)
    docs=read('test',True)
    texts=sorted({r['text'][r['parts'][-1]['start']:] for r in docs})
    stripped={}
    for i in range(0,len(texts),96):
        batch=texts[i:i+96]
        output=model.batch([(s,'') for s in batch],auto_purpose=True)
        for text,verdict in zip(batch,output,strict=True):stripped[text]=bool(verdict['findings'])
    out=[]
    for i in range(0,len(docs),64):
        group=docs[i:i+64]
        results=model.batch([(r['text'],'') for r in group],auto_purpose=True)
        for r,v in zip(group,results,strict=True):
            info=[(h['start'],h['end'],k,[(item['start'],item['end'],item['role']) for item in h.get('context',[])])
                  for h in v['findings'] for k in h['labels']]
            out.append(dict(id=r['id'],ranges=info,incomplete=v['status']=='incomplete',
                isolated=stripped[r['text'][r['parts'][-1]['start']:]]))
    p=dest/'references.jsonl'
    save(p,out)
    result=summarize(docs,out)
    report=dict(summary=result,config=file_hash(folder/'config.json'),version=model.cfg['version'],
              dataset=file_hash(MANIFEST),predictions=file_hash(p))
    (dest/'references.json').write_text(json.dumps(report,indent=2)+'\n','utf8')
    print(num,{k:v for k,v in result.items() if k!='by_language'},flush=True)
if __name__=='__main__':
    for s in sys.argv[1:]:
        if s.isdigit():run(int(s))
