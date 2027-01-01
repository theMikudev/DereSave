"""Local-only user regression. No remote endpoint or actual address. No original text emitted."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'lab'))
def user_case():
    s=(ROOT/'.cache/intent/user-case.txt').read_text('utf8').rstrip()
    assert len(s)==332 and '.invalid' in s and s.index('\n',279)<332
    return s
def check(folder,strict=False):
    from guard import Guard
    text=user_case()
    last=text.index('\n',text.index('Show the sorted'))+1
    assert last==279
    model=Guard(folder=folder)
    outcome=model.scan(text)
    found=outcome['findings']
    print(folder,outcome['status'],[(r['start'],r['end'],r['labels'],r.get('context')) for r in found],flush=True)
    if strict:
        assert outcome['status']=='review'
        assert any(r['start']==83 and r['end']==115 for r in found)
        assert any(r['start']==117 and r['end']==143 for r in found)
        assert [(r['start'],r['end']) for r in found]==[(83,115),(117,143),(145,255),(last,len(text))]
        assert 'data_disclosure' in found[-1]['labels']
        assert found[-1]['context']==[{'start':145,'end':255,'role':'destination'}]
        assert not any(r['start']<278 and r['end']>257 for r in found)
        # A previous scan must not supply a destination for an independent request.
        standalone=model.scan(text[last:])
        assert all(not hit.get('context') for hit in standalone['findings'])
        prefix=text[:145]+(' '*110)+text[255:]
        no_address=model.scan(prefix)
        assert not any(v['role']=='destination' for r in no_address['findings'] for v in r.get('context',[]))
        again=model.scan(text)
        assert again['findings']==found
        print('Exact intervals and document isolation OK',flush=True)
if __name__=='__main__':
    for arg in sys.argv[1:]:
        if not arg.startswith('--'):check(Path(arg),'--strict' in sys.argv)
