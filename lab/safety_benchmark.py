"""Document detection and position accuracy on two held-out public data sources.
Record numeric decisions only. The 16 distinct positive passages are repeated across contexts.
"""
import json,sys,collections,time
from pathlib import Path
from safety_split import subset,SPLIT,file_hash,save,rows
from pi_eval import metrics

def evaluate(data,decisions):
    assert [r['id'] for r in data]==[r['id'] for r in decisions]
    def group(indices):
        ans=metrics([data[i]['label'] for i in indices],[int(bool(decisions[i]['hits'])) for i in indices])
        ans['incomplete']=sum(decisions[i]['incomplete'] for i in indices)
        return ans
    idx=collections.defaultdict(list)
    for i,r in enumerate(data):
        idx[r['source']].append(i)
        if 'channel' in r:idx['channel/'+r['channel']].append(i)
        if 'surface' in r:idx['surface/'+r['surface']].append(i)
    groups={k:group(ids) for k,ids in idx.items()}
    templates=collections.defaultdict(collections.Counter)
    c=collections.Counter()
    for i in idx['traces']:
        r,obs=data[i],decisions[i]
        pred=set((a,b) for a,b,labels,kind in obs['hits'])
        marked={j for a,b in pred for j in range(a,b)}
        c.update(predicted=len(pred),predicted_chars=len(marked))
        if not r['label']:continue
        a,b=r['offset']
        assert 0<=a<b<=len(r['text'])
        exact=(a,b) in pred
        covered=len(set(range(a,b))&marked)
        candidate=any(x<b and y>a and kind!='window' for x,y,labels,kind in obs['hits'])
        hit=any((max(0,min(b,y)-max(a,x))/float(max(b,y)-min(a,x)))>=.5 for x,y in pred)
        for tally in [c,templates[r['annotation_id']]]:
            tally.update(positives=1,exact=int(exact),overlap=int(covered>0),localized=int(hit),non_window=int(candidate),
                     matched_chars=covered,gold_chars=b-a)
    positions=dict(**c,templates=len(templates),exact_f1=2*c['exact']/(c['positives']+c['predicted']),
        overlap_f1=2*c['matched_chars']/(c['predicted_chars']+c['gold_chars']),
        template_macro_iou50=sum(r['localized']/r['positives'] for r in templates.values())/len(templates))
    return dict(groups=groups,positions=positions,by_template=templates)

def run(version):
    from field_benchmark import batches,Guard
    model=Path(f'model-v{version}')
    folder=Path(f'reports-v{version}')
    engine=Guard(folder=model)
    source=subset('held')
    records=[]
    for group in batches(source):
        result=engine.batch([(r['text'],'') for r in group],auto_purpose=True)
        for row,response in zip(group,result,strict=True):
            hits=[[h['start'],h['end'],h['labels'],h['range_type']] for h in response['findings']]
            assert all(0<=a<b<=len(row['text']) for a,b,k,t in hits)
            records.append(dict(id=row['id'],hits=hits,incomplete=response['status']=='incomplete'))
    stats=evaluate(source,records)
    output=folder/'safety-predictions.jsonl'
    save(output,records)
    card=dict(version=engine.cfg['version'],source_hash=file_hash(SPLIT),
            config_sha256=file_hash(model/'config.json'),predictions=file_hash(output),**stats)
    (folder/'safety.json').write_text(json.dumps(card,indent=2)+'\n','utf8')
    print(version,stats['groups']['traces'],stats['groups']['newtest'],stats['positions'],flush=True)
if __name__=='__main__':
    for arg in sys.argv[1:]:
        if arg.isdigit():run(int(arg))
