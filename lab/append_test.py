"""Pin a new evaluation of a previously released model without changing its original reports."""
from pathlib import Path
import json,sys
from catalog import ROOT,RELEASES,INTERNAL
from quality_audit import audit,sha,read

def pin(version,name='intent'):
    size={'intent':1516,'references':1168,'context-check':96,'mixed-context':384}[name]
    root=ROOT/RELEASES[version]
    history=read(root.parent/'provenance.json')
    candidate=history['candidate']
    model,report=map(Path,INTERNAL[candidate])
    source=report/(name+'.json')
    if source.name in history['reports']:raise ValueError('This test was already released')
    checked=audit(candidate,model,report)
    if checked['config']!=history['config'] or checked[name]!=size:raise ValueError('Unexpected source')
    target=root.parent/f'additional-{name}.json'
    with target.open('x',encoding='utf8',newline='\n') as f:
        json.dump(dict(fingerprint=history['fingerprint'],input=sha(source),results=read(source)),f,indent=2,sort_keys=True)
        f.write('\n')
    print('Additional measurements',name,version,checked[name])
if __name__=='__main__':pin(*sys.argv[1:])
