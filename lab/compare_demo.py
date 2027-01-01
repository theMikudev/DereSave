"""Compare the local browser rules and Yandere on identical, already evaluated texts."""
import subprocess,sys,json
from pathlib import Path
from scorecards import score,parts,rows,D
from pi_sources import file_hash
from collections import Counter

def demo(records):
    data=b''.join((json.dumps(x['text'],ensure_ascii=False)+'\n').encode('utf8') for x in records)
    proc=subprocess.run(['node.exe' if sys.platform=='win32' else 'node','lab/baseline.cjs'],
                        input=data,stdout=subprocess.PIPE,timeout=60,check=True,
                        creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    return [json.loads(line) for line in proc.stdout.split(b'\n') if line]

def compare(n):
    directory=Path('reports-v'+n)
    cfg=Path('model-v'+n)/'config.json'
    stored=json.loads((directory/'span-metrics.json').read_bytes())
    proof=[cfg,Path('web/engine.js'),Path('lab/baseline.cjs'),Path('lab/compare_demo.py')]
    report={}
    for suite,file in [('fresh','fresh-96'),('challenge','challenge'),('synthetic','test')]:
        dataset=D/(file+'.jsonl')
        predictions=directory/('scorecard-'+suite+'.jsonl')
        proof.extend([dataset,predictions])
        docs=list(rows(dataset))
        fixed=demo(docs);out=list(rows(predictions))
        assert [x['id'] for x in docs]==[v['id'] for v in out] and len(fixed)==len(docs)
        for group,ids in parts(suite,docs):
            texts=[docs[i] for i in ids]
            rules=[fixed[i] for i in ids]
            metrics={'rules':score(texts,rules)}
            for mode in ('model','without_purpose'):
                pred=[out[i][mode] for i in ids]
                values=score(texts,pred);assert values==stored[group][mode]
                paired=Counter()
                for r,y,z in zip(texts,pred,rules,strict=True):
                    truth={(f['start'],f['end'],f['label']) for f in r['findings']}
                    ai=set(map(tuple,y))==truth
                    local=set(map(tuple,z))==truth
                    paired[('both' if local else 'model_only') if ai else ('rules_only' if local else 'neither')]+=1
                metrics[mode]=dict(**values,exact_documents=paired)
            report[group]=metrics
        print(n,suite,'rules and model (same text, no purpose)',*(tuple(round(x[k],4) for k in ('f1','partial_f1','fpr')) for x in [report[suite]['rules'],report[suite]['without_purpose']]),report[suite]['without_purpose']['exact_documents'])
    result=dict(version=json.loads(cfg.read_bytes())['version'],sha256={p.as_posix():file_hash(p) for p in proof},groups=report)
    (directory/'rules-contrast.json').write_text(json.dumps(result,indent=2)+'\n','utf8')

if __name__=='__main__':
    for number in sys.argv[1:]:
        assert number.isdecimal()
        compare(number)
