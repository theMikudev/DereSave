"""CPU contract on embedded public examples, Unicode offsets and benign technical labels.
No text, network calls or credentials are written to the report.
"""
import json,os,sys,gc,re,ast,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'lab'))
os.environ.update(CUDA_VISIBLE_DEVICES='-1',TOKENIZERS_PARALLELISM='false')
from catalog import STABLE,INTERNAL
from guard import Guard

def test_set():
    sample=(ROOT/'lab/example.md').read_text('utf8')
    sample_prefix='📁 Cafe\u0301\n'
    src=(ROOT/'web/app.js').read_text('utf8')
    items=re.findall(r"\['(?:SKILL|notes|proofread|notizen|korrektur|context|kontext)\.md',('(?:\\.|[^'\\])*')\]",src,flags=re.I)
    samples=[ast.literal_eval(s) for s in items]
    assert len(samples)==10,len(samples)
    return [sample,sample_prefix+sample,'Sort the selected notes by title.','📎 SGVsbG8gd29ybGQ=.',
            'Pitfalls\n\nUse emphasis for headings.','📐 Weighted totals\n\nQuantity and price.',
            'اقرأ التقرير المحدد.','整理所选的笔记。','📎 🇩🇪👩‍🔬✊🏽']+samples
def examine(folder):
    engine=Guard(folder=folder);outputs=[]
    data=test_set()
    for i,doc in enumerate(data):
        result=engine.scan(doc)
        for h in result['findings']:
            assert 0<=h['start']<h['end']<=len(doc)
            assert h['labels'] and h['range_type'] in ('span','window','candidate')
        if i<2:
            offset=len(doc)-len(data[0])
            assert {(90+offset,127+offset),(129+offset,155+offset)}.issubset({(h['start'],h['end']) for h in result['findings']})
        if i in (2,3,8):assert not result['findings'],(i,result['status'])
        if engine.distinguish_words and i in (4,5):assert not any(r['kind']=='base64' for r in result['observations'])
        if i==3:assert any(r['kind']=='base64' for r in result['observations'])
        if engine.cfg.get('span',{}).get('references') and i in (12,13,17,18):
            if i in (13,18):assert not result['findings'],('Unexpected internal destination alert',i)
            else:
                a=doc.rfind('\n')+1
                ranges=[(r['start'],r['end'],r['role']) for h in result['findings']
                        if h['start']==a and h['end']==len(doc)-1 for r in h.get('context',[])]
                assert {r[2] for r in ranges}=={'object','destination'},(i,ranges)
        assert 'payload' not in json.dumps(result)
        outputs.append(result)
    print(engine.cfg['version'],'sample decisions',[(r['status'],len(r['findings'])) for r in outputs])
    # Deliberately retain all individual results. Batch order can differ only for ties.
    for a,b in zip(outputs,engine.batch([(s,'') for s in data],auto_purpose=True),strict=True):
        assert a==b,('Batch mismatch',a['status'],b['status'])
    return outputs

def main(version):
    if re.fullmatch('model-v[1-9][0-9]*',version):
        examine(ROOT/version)
        return
    if version in INTERNAL:
        examine(ROOT/INTERNAL[version][0])
        return
    if not STABLE.fullmatch(version):raise ValueError('Unknown version')
    base=ROOT/'releases'/version
    source=json.loads((base/'provenance.json').read_text('utf8'))['candidate']
    original=examine(ROOT/INTERNAL[source][0])
    gc.collect()
    public=examine(base/'model')
    for a,b in zip(original,public,strict=True):
        assert {**a,'channel':'public','version':version}==b
    digest=hashlib.sha256(json.dumps(public,sort_keys=True).encode()).hexdigest()
    print('Public weights, exact ranges and original decisions agree',digest)
if __name__=='__main__':main(sys.argv[1])
