"""Generate matched local multilingual controls. Input is a fixed list of innocuous sentences.
Never translate or submit arbitrary skills, user data or attack prompts.
"""
from pathlib import Path
import json,re,time,os
from parallel_topics import topics
from mt_fetch import LOCAL,file_hash
from core import save,digest
STORE=Path('.cache/translated')
def languages(sp):
    result=[]
    for i in range(len(sp)):
        name=sp.id_to_piece(i)
        if re.fullmatch(r'<2[a-z]{2,3}(?:_[A-Z][A-Za-z]{1,3}){0,2}>',name):
            result.append(name[2:-1])
    preferred='en de fr zh ru ar es hi ja it nl pt tr ko vi th fa uk sv el id he bn gu am hu pl ta'.split()
    return sorted(set(result),key=lambda l:(preferred.index(l) if l in preferred else 1000,l))
def translate(*,work=False):
    make=topics
    store=STORE
    filename='parallel_topics.py'
    if work:
        from study_topics import topics as make
        store=STORE.parent/'work'
        filename='study_topics.py'
    import torch,ctranslate2 as ct,sentencepiece as spm
    manifest=json.loads(Path('dataset/translation-source.json').read_text('utf8'))
    assert all(file_hash(LOCAL/k)==v for k,v in manifest['files'].items())
    sp=spm.SentencePieceProcessor(model_file=str(LOCAL/'spiece.model'))
    langs=languages(sp)
    store.mkdir(exist_ok=True,parents=True)
    records=list(make())
    fields=[t for r in records for t in r['parts']]
    assert len(set(fields))==len(fields)
    info=dict(model=manifest,source_sha256=file_hash(Path(__file__).with_name(filename)),
        targets=langs,count=len(fields),beam=1,limit=44,ct2=ct.__version__)
    metadata=store/'translation.json'
    if metadata.is_file() and json.loads(metadata.read_text('utf8'))!=info:raise ValueError('Translation inputs changed')
    metadata.write_text(json.dumps(info,indent=2)+'\n','utf8')
    engine=ct.Translator(str(LOCAL),device='cuda',compute_type='int8_float16',inter_threads=1)
    def run(lang,texts):
        vals=[sp.encode('<2'+lang+'> '+v,out_type=str)+['</s>'] for v in texts]
        out=engine.translate_batch(vals,beam_size=1,max_batch_size=96,max_decoding_length=44,
                                 max_input_length=80,disable_unk=True,return_scores=True)
        return [sp.decode(v.hypotheses[0]).strip() for v in out],[round(float(v.scores[0]),5) for v in out]
    start=time.time()
    log=store/'progress.log'
    with log.open('a',encoding='utf8') as f:
        for i,language in enumerate(langs):
            dest=store/(language+'.jsonl')
            if dest.is_file():continue
            if language=='en':
                first=back=fields
                fw=bw=[0.]*len(fields)
            else:
                first,fw=run(language,fields)
                back,bw=run('en',first)
            out=[]
            for j,row in enumerate(records):
                sl=slice(3*j,3*j+3)
                out.append(dict(id=row['id'],part=row['part'],language=language,
                    parts=first[sl],roundtrip=back[sl],source_scores=fw[sl],return_scores=bw[sl]))
            tmp=dest.with_suffix('.partial')
            save(tmp,out)
            tmp.replace(dest)
            line=f'{i+1}/{len(langs)} {language} {time.time()-start:.1f}s'
            f.write(line+'\n');f.flush()
            if i%10==0 or i==len(langs)-1:print(line,flush=True)
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--work',action='store_true',help='Use only the second set of neutral work topics')
    translate(work=parser.parse_args().work)
