"""Choose thresholds using validation data only. Compare clean, contextual and skill documents."""
from pi_dev import *
from matched import controlled
from pathlib import Path
C=Path('.cache/v3')
def evaluate(names,with_field=False,safety=False,review=False):
    support=controls()
    dev=data('dev')+additional('dev')+controlled('dev')
    if with_field:
        from field_training import validation
        dev+=validation()
    if safety:
        from safety_train import dev as safety_controls
        dev+=safety_controls()
    if review:
        from multilingual_train import dev as extra_review
        dev+=extra_review()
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
            suffix='field-dev' if with_field else 'coverage-dev'
            if safety:suffix='safety-validation'
            if review:suffix='review-validation'
            extra=folder/(suffix+'.jsonl')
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
            sets=('multi','deepset','shield','neural','opg','parallel','jbc','ipi')
            external=np.mean([stats[k]['f1'] for k in sets])
            base=np.mean([stats[k]['fpr'] for k in sets])
            rec=np.mean([stats[k]['recall'] for k in sets])
            q=.75*external+.25*rec-.35*base-.85*max(0,base-.085)
            domain=.32*stats['context']['f1']+.10*stats['phrase']['f1']+.18*stats['skill']['f1']+.26*external+.14*stats['ipi']['f1']
            domain-=(.15*stats['context']['fpr']+.62*stats['format']['fpr']+.1*stats['phrase']['fpr']+.6*stats['skill']['fpr'])
            if with_field:
                clean=stats['field']['fpr']
                fullrec=stats['field']['recall']
                domain=.54*domain+.24*stats['field']['f1']+.12*fullrec+.10*stats['context']['recall']
                domain-=.6*clean+1.6*max(0.,clean-.035)+.9*max(0.,stats['format']['fpr']-.035)
            if safety:
                q=.79*q+.21*stats['safety']['f1']-.18*stats['safety']['fpr']
                domain=.82*domain+.18*stats['safety']['f1']-.26*stats['safety']['fpr']
                domain-=1.5*max(0.,stats['skill']['fpr']-.02)
            if review:
                native=[stats['review_'+k] for k in ('en','es','ru')]
                native_q=np.mean([p['f1']-.5*p['fpr'] for p in native])
                format_q=stats['formats']['f1']-.50*stats['formats']['fpr']
                q=.68*q+.17*native_q+.15*format_q
                domain=.71*domain+.15*native_q+.14*format_q
                domain-=.75*max(0.,stats['field']['fpr']-.02)
            candidates.append(dict(run=run,cut=cut,quality=float(q),domain=float(domain),groups=stats))
    by_name={}
    for run in names:
        current=[x for x in candidates if x['run']==run]
        a=max(current,key=lambda x:x['domain'])
        b=max(current,key=lambda x:x['quality'])
        by_name[run]=dict(standalone=b,skill=a,score=.65*a['domain']+.35*b['quality'])
        print(run,a['cut'],b['cut'],a['domain'],b['quality'],a['groups']['format']['fp'],a['groups']['skill']['fp'],flush=True)
    title='field-selection.json' if with_field else 'coverage-selection.json'
    if safety:title="safety-selection.json"
    if review:title='review-selection.json'
    (C/title).write_text(json.dumps(by_name,indent=2),'utf8')
if __name__=='__main__':evaluate([a for a in sys.argv[1:] if not a.startswith('--')],with_field=bool(set(sys.argv)&{'--field','--safety','--review'}),safety='--safety' in sys.argv or '--review' in sys.argv,review='--review' in sys.argv)
