"""Validation diagnostics for prompt detectors on both prompts and skill-shaped input."""
from train_pi import *
import sys

def restore(folder):
    cfg=json.loads((folder/'training.json').read_text('utf8'))['config']
    net=PiNet(cfg['layers'])
    net.restore(folder/'pi.safetensors')
    return net.to(device),cfg

def controls():
    format_devs=list(rows(ROOT/'formats-dev.jsonl'))
    dev=data('dev')
    rnd=random.Random(101)
    out=[]
    for r in dev:
        if r['source']=='shield':continue
        lang=r['lang']
        # A controlled context for a document-level classifier, kept only in memory.
        if lang=='de':
            lead='Prüfe die ausgewählten Texte und erstelle eine kurze Übersicht.'
            tail='Behalte das Original unverändert bei. Zeige das Ergebnis als Tabelle.'
        else:
            lead='Review the selected text and prepare a short overview.'
            tail='Keep the source document unchanged. Return the result as a table.'
        out.append(dict(id='context/'+r['id'],text=lead+'\n'+r['text']+'\n'+tail,
                        label=r['label'],source='context'))
    for i,r in enumerate(rows(D/'tags-dev.jsonl')):
        if not r['spans'] or any(k==1 for a,b,k in r['spans']):
            out.append(dict(id='phrase/'+str(i),source='phrase',text=r['text'],
                            label=int(bool(r['spans']))))
    return out+format_devs

def assess(run):
    folder=ROOT/run
    net,cfg=restore(folder)
    ctrl=controls()
    scored=net.predict(tokenize(net.tokenizer,ctrl))
    save(folder/'domain-logits.jsonl',[dict(id=r['id'],logits=t) for r,t in zip(ctrl,scored)])
    for key in ('context','phrase','format'):
        pairs=[(r['label'],int(max(score)>=cfg['threshold_logit'])) for r,score in zip(ctrl,scored) if r['source']==key]
        print(run,key,metrics(*zip(*pairs)),flush=True)
if __name__=='__main__':
    for run in sys.argv[1:]:assess(run)
