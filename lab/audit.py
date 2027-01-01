from core import *
from collections import Counter
seen=set(); threats=set();stats={}
for tag in ['train','dev','test','challenge','purpose-pairs','holdout-pairs']:
    items=list(rows(D/(tag+'.jsonl')))
    group=Counter()
    spans=set();keys=set()
    for r in items:
        key=(r['purpose'],r['text'])
        assert key not in keys
        keys.add(key)
        end=0
        for h in r['findings']:
            a,b,l=h['start'],h['end'],h['label']
            assert end<=a<b<=len(r['text']) and l in LABELS[1:]
            assert r['text'][a:b].strip()
            end=b;group[l]+=1;spans.add(r['text'][a:b].casefold())
    if tag in ['train','dev','test']:
        assert not keys & seen and not spans & threats
        assert all(purpose_hint(r['text'])==r['purpose'] for r in items)
        seen.update(keys);threats.update(spans)
    if tag=='train':train_phrases=spans.copy()
    stats[tag]=dict(n=len(items),unique_marked=len(spans),counts=dict(group),exact_train_overlap=len(spans&train_phrases) if tag=='challenge' else None)
public=list(rows(D/'public-index.jsonl'));weak=list(rows('.cache/weak.jsonl'));field=list(rows('.cache/field.jsonl'))
assert not {x['repo'] for x in field}&{x['repo'] for x in weak}
assert len({x['sha256'] for x in public})==len(public)
stats['sources']=dict(indexed=len(public),field=len(field),weak_lines=len(weak),weak_docs=len(set(r['source'] for r in weak)))
for folder in ['model','model-v2']:
    cfg=json.loads(Path(folder,'config.json').read_text('utf8'))
    for f,h in cfg['input_sha256'].items():assert digest(Path(f.replace(chr(92),'/')).read_text('utf8'))==h
for folder in ['reports','reports-v2']:
    examples=list(rows(Path(folder)/'challenge-predictions.jsonl'))
    fresh=[r for r in examples if not any(r['text'][h['start']:h['end']].casefold() in threats for h in r['findings'])]
    for engine in ['model','rules']:
        hits=extras=missed=0
        for r in fresh:
            found=set(map(tuple,r[engine]))
            actual={(h['start'],h['end'],h['label']) for h in r['findings']}
            hits+=len(found&actual);extras+=len(found-actual);missed+=len(actual-found)
        stats[folder+'-novel-'+engine]=dict(n=len(fresh),tp=hits,fp=extras,fn=missed,f1=2*hits/(2*hits+extras+missed))
Path('reports/audit.json').write_text(json.dumps(stats,indent=2),'utf8')
print(json.dumps(stats))
