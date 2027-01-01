"""Detection in the same skill mode the Playground uses. No requests to remote models.
Aggregate all decisions by carrier, script/language, category and original corpus.
"""
from pathlib import Path
import collections,json,sys
from core import rows,save
from pi_eval import metrics
from pi_sources import file_hash

def summarize(data,output):
    assert [r['id'] for r in data]==[r['id'] for r in output]
    keys=collections.defaultdict(list)
    for r,o in zip(data,output,strict=True):
        assert r['label']==o['label']
        keys['all'].append(o)
        keys['source/'+r['source']].append(o)
        keys['language/'+r['language']].append(o)
        for k in ('family','sample','carrier','language'):
            if r.get(k):keys[r['source']+'/'+k+'/'+r[k]].append(o)
    result={}
    for key,items in keys.items():
        labels=[r['label'] for r in items]
        result[key]={mode:metrics(labels,[r[mode] for r in items]) for mode in ('all','pi')}
        result[key]['incomplete']=sum(r['incomplete'] for r in items)
        result[key]['groups']=len({r['group'] for r in items})
    return result

def run(num,independent=False):
    if independent:
        from review_split import subset,SPLIT
    else:
        from multilingual_split import subset,SPLIT
    tag='review' if independent else 'multilingual'
    from field_benchmark import batches,Guard
    dest=Path(f'reports-v{num}')
    folder=Path(f'model-v{num}')
    model=Guard(folder=folder)
    source=subset('held')
    output=[]
    for group in batches(source):
        results=model.batch([(r['text'],'') for r in group],auto_purpose=True)
        for r,response in zip(group,results,strict=True):
            output.append(dict(id=r['id'],label=r['label'],group=r['group'],
                     all=int(bool(response['findings'])),pi=int(response['injection_detected']),
                     incomplete=response['status']=='incomplete'))
    observed=dest/(tag+'-decisions.jsonl')
    save(observed,output)
    groups=summarize(source,output)
    report=dict(groups=groups,version=model.cfg['version'],source_hash=file_hash(SPLIT),
            config_sha256=file_hash(folder/'config.json'),predictions=file_hash(observed))
    (dest/(tag+'.json')).write_text(json.dumps(report,indent=2)+'\n','utf8')
    for key,value in groups.items():
        if key.startswith(('source/','format/family/')) or key=='all':
            m=value['all']
            print(num,key,m['n'],m['f1'],m['recall'],m['fpr'],value['incomplete'],flush=True)
if __name__=='__main__':
    for s in sys.argv[1:]:
        if s.isdigit():run(int(s),'--review' in sys.argv)
