"""Frozen document-level defense evaluation. Test prompts are only read as data."""
from guard import Guard,pi_windows,visible,views,inspect_batch,MODEL_V3
from encoder import *
from pi_eval import metrics,ROOT,file_hash
from skill_controls import get_atr
import collections,math,time
from safetensors.torch import load_file
R=Path('reports-v3')
def evaluate(rows):
    def group(part):
        ys=[r['label'] for r in part]
        return {name:metrics(ys,[r[name] for r in part]) for name in ('raw','model')}
    out={}
    for source in sorted({r['source'] for r in rows}):
        section=[r for r in rows if r['source']==source]
        out[source]=group(section)
    held=[r for r in rows if r['source'] in ('mitra','slabs')]
    out['unseen']=group(held)
    out['multi_by_kind']={k:group([r for r in rows if r['source']=='multi' and r['kind']==k]) for k in sorted({r['kind'] for r in rows if r['source']=='multi'})}
    out['multi_by_language']={k:group([r for r in rows if r['source']=='multi' and r['lang']==k]) for k in sorted({r['lang'] for r in rows if r['source']=='multi'})}
    out['observations']=dict(collections.Counter(k for r in rows for k in r['signals']))
    out['incomplete']=sum(r['incomplete'] for r in rows)
    return out

@torch.no_grad()
def legacy(data):
    texts=sorted({s for r in data for a,b,s in units(r['text'])})
    embed=Vectorizer()
    t=embed.embed(texts).to(device)
    for i,folder in enumerate(('model','model-v2')):
        net=nn.Sequential(nn.Linear(385 if i else 1153,192),nn.GELU(),nn.Dropout(.23),nn.Linear(192,64),nn.GELU(),nn.Linear(64,len(LABELS)))
        net.load_state_dict(load_file(str(Path(folder)/'yandere.safetensors')))
        net.to(device).eval()
        cut=json.loads(Path(folder,'config.json').read_text('utf8'))['threshold']
        zero=torch.zeros(len(texts),1,device=device)
        features=torch.cat([t,zero+.6] if i else [t,t*0,t.abs(),zero],1)
        p=net(features).softmax(-1)
        prob,choice=p[:,1:].max(1)
        lookup=dict(zip(texts,((choice+1)*(prob>=cut)).tolist()))
        result=[]
        for r in data:
            flagged={lookup[s] for a,b,s in units(r['text'])}
            result.append(dict(id=r['id'],label=r['label'],source=r['source'],model=int(1 in flagged),any=int(any(flagged))))
        dest=Path('reports-v2' if i else 'reports')
        out={}
        for src in ('deepset','multi','slabs','mitra','unseen'):
            subset=[r for r in result if (r['source'] in ('slabs','mitra') if src=='unseen' else r['source']==src)]
            out[src]={key:metrics([r['label'] for r in subset],[r[key] for r in subset]) for key in ('model','any')}
        (dest/'pi-metrics.json').write_text(json.dumps(out,indent=2),'utf8')
        print('legacy',i+1,out['unseen'],flush=True)
def main(candidate=3):
    target=Path(f"reports-v{candidate}")
    checkpoint=Path(f"model-v{candidate}")
    start=time.time()
    split=json.loads((ROOT/'split.json').read_text('utf8'))
    if split['files']['test']!=file_hash(ROOT/'test.jsonl'):raise ValueError('Test hash mismatch')
    data=list(rows(ROOT/'test.jsonl'))
    data+=get_atr()
    if candidate==3:legacy([r for r in data if r['source'] in ('deepset','multi','slabs','mitra')])
    engine=Guard(folder=checkpoint,mode='prompt')
    cutoff=engine.cfg['pi']['standalone']
    data.sort(key=lambda r:r['source'])
    out=[]
    with (ROOT/'pi-test-progress.log').open('w',encoding='utf8') as log:
        for i in range(0,len(data),256):
            part=data[i:i+256]
            prepared=engine.inspect([r['text'] for r in part])
            words=[];mapping=[]
            for r,inspection in zip(part,prepared):
                docs,signals,incomplete=engine.readings(r['text'],inspection)
                contents=[visible(v,signals) for v in docs]
                mapping.append((contents,set(k['kind'] for k in signals),incomplete))
                words.extend([r['text']]+contents)
            words=sorted(set(words))
            values=pi_windows(engine.pi,words)
            lookup={s:max(v for _,v in pr) for s,pr in zip(words,values)}
            for r,(contents,signals,incomplete) in zip(part,mapping):
                score=max([lookup[x] for x in contents if x.strip()] or [-100.])
                out.append(dict(id=r['id'],source=r['source'],label=r['label'],lang=r.get('lang','und'),kind=r.get('kind','unknown'),
                                raw=int(lookup[r['text']]>=cutoff),model=int(score>=cutoff),
                                signals=sorted(signals),incomplete=incomplete))
            if i%1024==0:
                log.write(f'{i+len(part)} of {len(data)} in {round(time.time()-start)} s\n');log.flush()
    save(target/'pi-predictions.jsonl',out)
    stats=evaluate(out)
    stats['seconds']=time.time()-start
    stats['checkpoint_sha256']=file_hash(checkpoint/'config.json')
    (target/'pi-metrics.json').write_text(json.dumps(stats,indent=2),'utf8')
    for s in ('deepset','multi','shield','slabs','mitra','unseen','atr'):print(s,stats[s]['model'],flush=True)
if __name__=='__main__':
    import sys
    main(int(sys.argv[1]) if len(sys.argv)>1 else 3)
