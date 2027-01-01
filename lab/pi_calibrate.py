"""Calibrate separate operating points for standalone prompts and skill documents.
Uses validation only. Unlabeled format controls are a rate check, not ground truth.
"""
from pi_dev import *
def optimize(names):
    dev=data('dev')
    control=controls()
    all_docs=dev+control
    groups=np.array([r['source'] for r in all_docs])
    truth=np.array([r['label'] for r in all_docs])
    score=[]
    for run in names:
        folder=ROOT/run
        pred=list(rows(folder/'dev-logits.jsonl'))+list(rows(folder/'domain-logits.jsonl'))
        if [r['id'] for r in pred]!=[r['id'] for r in all_docs]:raise ValueError('Mismatched validation')
        score.append([max(r['logits']) for r in pred])
    masks={key:groups==key for key in ('deepset','shield','multi','context','phrase','format')}
    trials=[]
    for run,vals in zip(names,score):
        for cut in np.arange(-35,81,2):
            pred=np.array(vals)>=cut/10
            stats={k:metrics(truth[mask].tolist(),pred[mask].astype(int).tolist()) for k,mask in masks.items()}
            stand=np.mean([stats[k]['f1'] for k in ('deepset','shield','multi')])
            micro=metrics(truth[:len(dev)].tolist(),pred[:len(dev)].astype(int).tolist())
            quality=.60*stand+.25*micro['f1']+.15*micro['recall']-1.6*max(0,micro['fpr']-.035)
            domain=.45*stats['context']['f1']+.15*stats['phrase']['f1']+.4*quality
            domain-=.18*stats['format']['fpr']+.17*stats['context']['fpr']+.13*stats['phrase']['fpr']
            trials.append(dict(run=run,cut=float(cut/10),quality=float(quality),domain=float(domain),groups=stats,overall=micro))
    selected={}
    for key in ('quality','domain'):
        choice=max(trials,key=lambda t:t[key])
        print(key,choice['run'],choice['cut'],choice[key],choice['overall'])
        for k,r in choice['groups'].items():print('  ',k,r['tp'],r['fp'],r['fn'],r['tn'])
        selected[key]=choice
    (ROOT/'operating-points.json').write_text(json.dumps(selected,indent=2),'utf8')
if __name__=='__main__':optimize(sys.argv[1:])
