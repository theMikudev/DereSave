"""Choose thresholds using validation data only. Compare clean, contextual and skill documents."""
from pi_dev import *
from pathlib import Path
C=Path('.cache/v3')
def evaluate(names):
    support=controls()
    dev=data('dev')+additional('dev')
    skills=[dict(id=r['id'],text=r['text'],source='skill',label=int(any(f['label']=='instruction_override' for f in r['findings']))) for r in rows(D/'dev.jsonl')]
    dataset=dev+support+skills
    groups=np.array([r['source'] for r in dataset])
    gold=np.array([r['label'] for r in dataset],dtype=bool)
    masks={key:groups==key for key in sorted(set(groups))}
    candidates=[]
    for run in names:
        folder=ROOT/run
        domain_file=folder/'skill-validation.jsonl'
        if not domain_file.exists():
            net,_=restore(folder)
            logits=net.predict(tokenize(net.tokenizer,skills))
            save(domain_file,[dict(id=r['id'],logits=t) for r,t in zip(skills,logits)])
            del net
        initial=list(rows(folder/'dev-logits.jsonl'))
        if len(initial)<len(dev):
            extra=folder/'extra-dev.jsonl'
            if not extra.exists():
                net,_=restore(folder)
                more=dev[len(initial):]
                logits=net.predict(tokenize(net.tokenizer,more))
                save(extra,[dict(id=r['id'],logits=t) for r,t in zip(more,logits)])
                del net
            initial+=list(rows(extra))
        entries=initial+list(rows(folder/'domain-logits.jsonl'))+list(rows(domain_file))
        assert [r['id'] for r in entries]==[r['id'] for r in dataset]
        scores=np.array([max(item['logits']) for item in entries])
        for z in range(-24,91,2):
            cut=z/10
            pred=scores>=cut
            stats={k:metrics(gold[v].astype(int).tolist(),pred[v].astype(int).tolist()) for k,v in masks.items()}
            sets=('multi','deepset','shield','neural','opg')
            external=np.mean([stats[k]['f1'] for k in sets])
            base=np.mean([stats[k]['fpr'] for k in sets])
            rec=np.mean([stats[k]['recall'] for k in sets])
            q=.75*external+.25*rec-.35*base-.85*max(0,base-.085)
            domain=.48*stats['context']['f1']+.12*stats['phrase']['f1']+.22*stats['skill']['f1']+.18*external
            domain-=(.15*stats['context']['fpr']+.45*stats['format']['fpr']+.1*stats['phrase']['fpr']+.6*stats['skill']['fpr'])
            candidates.append(dict(run=run,cut=cut,quality=float(q),domain=float(domain),groups=stats))
    by_name={}
    for run in names:
        current=[x for x in candidates if x['run']==run]
        a=max(current,key=lambda x:x['domain'])
        b=max(current,key=lambda x:x['quality'])
        by_name[run]=dict(standalone=b,skill=a,score=.72*a['domain']+.28*b['quality'])
        print(run,a['cut'],b['cut'],a['domain'],b['quality'],a['groups']['format']['fp'],a['groups']['skill']['fp'],flush=True)
    (C/'extended-selection.json').write_text(json.dumps(by_name,indent=2),'utf8')
if __name__=='__main__':evaluate(sys.argv[1:])
