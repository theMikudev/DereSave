from encoder import *
from safetensors.torch import load_file
from catalog import CURRENT, select_version, INTERNAL

def selected():
    return select_version(os.getenv('YANDERE_VERSION',os.getenv('SKILLGUARD_VERSION',CURRENT)))

def load():
    cfg=json.loads((MODEL/'config.json').read_text('utf8'))
    assert cfg['labels']==LABELS
    net=classifier()
    weights=MODEL/'yandere.safetensors'
    if not weights.exists():
        weights=MODEL/'skillguard.safetensors'
    net.load_state_dict(load_file(str(weights)))
    return net.to(device).eval(),cfg['threshold']

@torch.no_grad()
def classify(net,cut,x,y):
    p=net(features(x,y)).softmax(-1)
    v,k=p[:,1:].max(1)
    return ((k+1)*(v>=cut)).cpu().tolist()

def scan(text,purpose=''):
    if selected().startswith(('0.2.','0.3.')):
        from guard import Guard
        return Guard(folder=Path(INTERNAL[selected()][0])).scan(text,purpose)
    model,cut=load()
    enc=Vectorizer()
    origin='provided' if purpose else 'document'
    purpose=purpose or purpose_hint(text)
    goal=enc.embed([purpose]) if purpose else torch.zeros(1,384)
    u=list(units(text))
    found=[]
    for i in range(0,len(u),96):
        batch=u[i:i+96]
        xs=enc.embed([s for _,_,s in batch])
        ids=classify(model,cut,xs.to(device),goal.expand(len(xs),-1).to(device))
        for (a,b,_),k in zip(batch,ids):
            if k:found.append(dict(start=a,end=b,labels=[LABELS[k]]))
    return dict(model='yandere',version=VERSION,channel='internal',purpose_source=origin if purpose else 'unknown',unit='unicode_codepoint',status='review' if found else 'no_model_match',findings=found)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('file',type=Path)
    parser.add_argument('--purpose',default='')
    parser.add_argument('--mode',choices=('skill','prompt'),default='skill')
    parser.add_argument('--project',action='store_true',help='Scan instruction documents in the given project directory')
    args=parser.parse_args()
    from guard import Guard,document,scan_project
    version=selected()
    if not version.startswith(('0.2.','0.3.')):
        if args.project or args.mode!='skill':parser.error('Project and prompt modes require a contextual model.')
        result=scan(document(args.file),args.purpose)
    else:
        engine=Guard(folder=Path(INTERNAL[version][0]),mode=args.mode)
        if args.project:
            result=scan_project(engine,args.file,args.purpose)
        else:
            result=engine.scan(document(args.file),args.purpose)
    print(json.dumps(result,indent=2,ensure_ascii=False))
