"""Compute compact exact/partial scores with the native benchmark's metric definitions."""
from pathlib import Path
import json,sys,hashlib
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'lab'))
from scorecards import score
def main():
    dataset=ROOT/'dataset/fresh-96.jsonl'
    rows=[json.loads(line) for line in dataset.read_bytes().splitlines()]
    result={}
    for v in json.loads((ROOT/'releases/approved.json').read_bytes()):
        info=json.loads((ROOT/'.cache/browser-check'/v/'results.json').read_bytes())
        assert info['version']==v and info['suite']==hashlib.sha256(dataset.read_bytes()).hexdigest()
        assert info['archive']==hashlib.sha256((ROOT/'web/models'/('yandere-'+v+'.zip')).read_bytes()).hexdigest()
        res=score(rows,[p['found'] for p in info['out']])
        result[v]={**{k:info[k] for k in ('version','suite','archive','device')},**res}
        print(v,{k:res[k] for k in ['f1','partial_f1','false_alarm_docs','clean_docs','tp','fp','fn']})
    (ROOT/'reports/compact-scores.json').write_text(json.dumps(result,indent=2)+'\n','utf8')
if __name__=='__main__':main()
