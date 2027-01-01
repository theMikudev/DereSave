"""Replay the second work-skill test against frozen models. Original labels/offsets never change."""
from language_benchmark import (predict,summarize,save,rows,Path,json,sys,INTERNAL,
                Vectorizer,legacy_predictions,legacy_models,Guard,gc,file_hash)
from work_pairs import ROOT,MANIFEST,QUALITY

def retain(folder,version,data,items,f):
    result=summarize(data,items)
    by_position={}
    for pos in (0,1):
        ids=[i for i,r in enumerate(data) if r['position']==pos]
        by_position[str(pos)]=summarize([data[i] for i in ids],[items[i] for i in ids])['total']
    print(version,'work',result['total'],flush=True)
    target=Path(folder)
    (target/'work-languages.json').write_text(json.dumps(dict(**result,version=version,
        dataset=file_hash(f),position=by_position),indent=2)+'\n','utf8')
    save(target/'work-languages.jsonl',[dict(id=r['id'],pred=p,incomplete=inc) for r,(p,inc) in zip(data,items,strict=True)])
def evaluate(versions):
    f=ROOT/'skills-test.jsonl'
    approved=json.loads(MANIFEST.read_text('utf8'))
    assert file_hash(QUALITY)==approved['quality_sha256'] and file_hash(f)==approved['counts']['test']['sha256']
    data=list(rows(f))
    if 1 in versions or 2 in versions:
        vec=Vectorizer()
        for i,g in enumerate(legacy_predictions(vec,legacy_models(),data)):
            name=('0.1.0-alpha.1','0.1.0-alpha.2')[i]
            retain(INTERNAL[name][1],name,data,[(x[0],False) for x in g],f)
        del vec;gc.collect()
    for i in versions:
        if i<3:continue
        net=Guard(Path(f'model-v{i}'))
        retain(f'reports-v{i}',net.cfg['version'],data,predict(net,data),f)
        del net;gc.collect()
if __name__=='__main__':evaluate([int(x) for x in sys.argv[1:] if x.isdigit()])
