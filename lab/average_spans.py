"""Weight-space interpolation between a resume checkpoint and its fine-tuning ancestor.
No training or model selection on the test data. Evaluate whole development groups.
"""
from train_spans import evaluate
from semantics import windows,SpanNet,load_file,save_file,Path,rows,D,device,json,torch
from matched import tag_examples
from work_pairs import actions
from reference_data import read,MANIFEST,file_hash
from statistics import mean

def run(name='span-g',parent='span-d',child='span-f'):
    p=Path('.cache/v3')
    out=p/name
    out.mkdir(exist_ok=True)
    file=out/'training.json'
    if file.exists():raise FileExistsError(name)
    def load(n):return load_file(str(p/n/'tagger.safetensors'))
    par,adapt=load(parent),load(child)
    assert set(par)==set(adapt)
    train=json.loads((p/child/'training.json').read_bytes())['config']
    assert train['resume']==parent and train['inputs']==file_hash(MANIFEST)
    inputs={k.as_posix():file_hash(k) for k in (p/parent/'tagger.safetensors',p/child/'tagger.safetensors',
                 p/child/'training.json',D/'tags-dev.jsonl',D/'matched-splits.json',D/'work-pairs.json',MANIFEST)}
    original=list(rows(D/'tags-dev.jsonl'))
    new=list(tag_examples('dev'))+list(actions('dev'))
    controls=[]
    for r in read('dev'):
        if r['lang']=='und':continue
        txt=r['text']
        controls.append(dict(text=txt,source='descriptive',spans=[[0,len(txt),5]] if r['role']=='action' else []))
    all_rows=original+new+controls
    words=[r['text'] for r in all_rows]
    net=SpanNet(train['layers'],train['recurrent']).to(device).eval()
    net.international=True
    segs=windows(net.tokenizer,words)
    choices=[]
    def average(w):return {k:torch.lerp(v,adapt[k],w) for k,v in par.items()}
    for step in (0.,.1,.2,.3,.4,.5,.65,.8,1.):
        net.load_state_dict(average(step),strict=False)
        pred=net.tag(words,segs)
        x=len(original);y=x+len(new)
        a,b,c=(evaluate(rs,ps) for rs,ps in [(original,pred[:x]),(new,pred[x:y]),(controls,pred[y:])])
        d=c['risk']
        before=a['risk']
        # A safety error costs much more than an action boundary on neutral text.
        merit=(.48*before['f1']+.12*a['action']['f1']+.12*b['action']['f1']+.04*c['action']['f1']
               -.28*d['false']/d['n']-.03*min(d['false']/d['n']*45,1)
               -.14*before['false']/max(1,before['clean']))
        row=dict(fraction=step,score=merit,original=a,work=b,roles=c)
        choices.append(row)
        print(step,'dev risk',before['f1'],'action',a['action']['f1'],b['action']['f1'],
                'reference false alerts',d['false'],'/',d['n'],'merit',round(merit,6),flush=True)
    best=max(choices,key=lambda x:x['score'])
    weights=average(best['fraction'])
    save_file(weights,str(out/'tagger.safetensors'))
    config=dict(epochs=len(choices),inputs=file_hash(MANIFEST),layers=train['layers'],recurrent=train['recurrent'],
                parent=parent,child=child,blend=best['fraction'],sources=inputs)
    file.write_text(json.dumps(dict(config=config,progress=choices),indent=2)+'\n','utf8')
    print('chosen',best['fraction'])
if __name__=='__main__':run()
