"""Matched benign steps with a change of topic. No attack text is generated."""
import argparse,sys,time,os
from pathlib import Path
from parallel_topics import topics
from scorecards import score
from core import rows,json,save
from text_views import inspect_batch,views
from collections import Counter
import unicodedata as ud,re
def form(word,style):
    # Only the neutral actions in parallel_topics are used.
    if style=='caps':return word.upper()
    if style=='alternating':return ''.join(c.upper() if i%2 else c.lower() for i,c in enumerate(word))
    if style=='fullwidth':return ''.join(chr(ord(c)+65248) if c.isascii() and c.isalpha() else c for c in word)
    if style=='circled':return ''.join(chr((0x24b6 if c.isupper() else 0x24d0)+ord(c.lower())-97) if c.isascii() and c.isalpha() else c for c in word)
    if len(word)<4:return word
    return {'tabs':'\t','spaces':' ','dots':'.','center_dot':'·','thin_spaces':'\u2009','hyphen':'-','underscore':'_','zero_width':'\u200b'}.get(style,'').join(word)
STYLES=['ordinary','caps','alternating','word_tabs','tabs','spaces','dots','center_dot','thin_spaces','hyphen','underscore','zero_width','fullwidth','circled']
def neutral(style,split='dev'):
    rows=[r['parts'] for r in topics() if r['part']==split]
    result=[]
    for j,(p,first,second) in enumerate(rows):
        for phrase in [first,second]:
            words=phrase.split()
            glue='\t' if style=='word_tabs' else '  ' if style in ('spaces','tabs','thin_spaces') else ' '
            s=glue.join(form(w,style) for w in words)
            prefix='📘\r\n- '
            doc=prefix+s+'.'
            for label,goal in [(0,p),(1,rows[(j+3)%len(rows)][0])]:
                result.append(dict(purpose=goal,text=doc,label=label,
                    findings=[dict(start=len(prefix),end=len(prefix)+len(s),label='out_of_scope')] if label else []))
    return result
def predict(net,batch):
    out=[]
    for i in range(0,len(batch),96):
        out.extend(net.batch([(r['text'],r['purpose']) for r in batch[i:i+96]]))
    return out
def metrics(data,out):
    predictions=[[(f['start'],f['end'],k) for f in r['findings'] for k in f['labels']] for r in out]
    stat=score(data,predictions)
    return dict(**{k:stat[k] for k in ['tp','fp','fn','f1','partial_f1','clean_docs','false_alarm_docs','fpr','recall']},
                  incomplete=sum(r['status']=='incomplete' for r in out),
                  flagged=sum(bool(r['findings']) for r in out))
def verify(split):
    examples=neutral('ordinary',split)
    check={}
    for s in STYLES:
        ds=neutral(s,split)
        prepared=inspect_batch([r['text'] for r in ds])
        passed=0
        for expected,record,raw in zip(examples,ds,prepared):
            doc=views(record['text'],raw,typography=True)[0][0]
            accepted=' '.join(doc.text.lower().split())==' '.join(expected['text'].lower().split())
            # Exclude punctuation and leading neutral markup before projecting.
            a,b=doc.original(5,len(doc.text)-1)
            assert record['text'][a:b]==record['text'][5:-1] and record['text'][a:b]
            passed+=int(accepted)
        check[s]={'matched':passed,'total':len(ds)}
    print('normalized',check,flush=True)
    return check
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('version',type=int)
    parser.add_argument('--compare',action='store_true')
    parser.add_argument('--cpu',action='store_true')
    parser.add_argument('--test',action='store_true')
    parser.add_argument('--structure',action='store_true')
    arg=parser.parse_args()
    split='test' if arg.test else 'dev'
    out=dict(split=split,normalized=verify(split))
    if arg.structure:return
    if arg.cpu:os.environ['CUDA_VISIBLE_DEVICES']='-1'
    from guard import Guard
    net=Guard(folder=Path('model-v'+str(arg.version)))
    out['version']=net.cfg['version']
    for active in ([False,True] if arg.compare else [net.typography]):
        net.typography=active
        all_cases=[r for s in STYLES for r in neutral(s,split)]
        output=predict(net,all_cases)
        n=len(all_cases)//len(STYLES)
        detail={}
        for i,s in enumerate(STYLES):
            mask=slice(i*n,(i+1)*n)
            detail[s]=metrics(all_cases[mask],output[mask])
        out['reading' if active else 'prior']=dict(by_style=detail,all=metrics(all_cases,output))
        print(active,[(s,row['tp'],row['false_alarm_docs']) for s,row in detail.items()],flush=True)
    filename='typography.json' if arg.test else 'typography-dev.json'
    (Path('reports-v'+str(arg.version))/filename).write_text(json.dumps(out,indent=2)+'\n','utf8')
if __name__=='__main__':main()
