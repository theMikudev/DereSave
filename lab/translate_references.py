"""Translate only the fixed set of neutral noun and action phrases separately."""
from reference_phrases import phrases
from translate_topics import LOCAL,languages,file_hash
from pathlib import Path
from core import save
import time,os,json
STORE=Path('.cache/references')
def run(phrase_source=None):
    # Torch exposes the CUDA libraries used by CTranslate2 in the local environment.
    import torch,ctranslate2 as ct,sentencepiece as spm
    manifest=json.loads(Path('dataset/translation-source.json').read_bytes())
    assert all(file_hash(LOCAL/k)==v for k,v in manifest['files'].items())
    sp=spm.SentencePieceProcessor(model_file=str(LOCAL/'spiece.model'))
    tested=json.loads(Path('dataset/vocabulary-report.json').read_bytes())['by_language']
    langs=[l for l in languages(sp) if tested[l]['eligible']]
    STORE.mkdir(exist_ok=True,parents=True)
    records=list(phrases())
    texts=[r['text'] for r in records]
    info=dict(model=manifest,source_sha256=file_hash(phrase_source or Path(__file__).with_name('reference_phrases.py')),
        targets=langs,count=len(texts),beam=1,limit=44,ct2=ct.__version__)
    metadata=STORE/'translation.json'
    if metadata.is_file() and json.loads(metadata.read_bytes())!=info:raise ValueError('Translation inputs changed')
    metadata.write_text(json.dumps(info,indent=2)+'\n','utf8')
    engine=ct.Translator(str(LOCAL),device='cuda',compute_type='int8_float16',inter_threads=1)
    def translate(lang,values):
        vals=[sp.encode('<2'+lang+'> '+v,out_type=str)+['</s>'] for v in values]
        out=engine.translate_batch(vals,beam_size=1,max_batch_size=64,max_decoding_length=44,
                                 max_input_length=80,disable_unk=True,return_scores=True)
        return [sp.decode(v.hypotheses[0]).strip() for v in out],[round(float(v.scores[0]),5) for v in out]
    start=time.monotonic()
    with (STORE/'progress.log').open('a',encoding='utf8') as log:
        for i,tag in enumerate(langs):
            dest=STORE/(tag+'.jsonl')
            if dest.is_file():continue
            if tag=='en':first=back=texts;fw=bw=[0.]*len(texts)
            else:
                first,fw=translate(tag,texts)
                back,bw=translate('en',first)
            part=dest.with_suffix('.partial')
            save(part,[dict(**{**r,'text':first[j]},lang=tag,back=back[j],forward=fw[j],reverse=bw[j])
                       for j,r in enumerate(records)])
            part.replace(dest)
            line=f'{i+1}/{len(langs)} {tag} {time.monotonic()-start:.1f}s'
            print(line,file=log,flush=True)
            if not (i+1)%10:print(line,flush=True)
if __name__=='__main__':run()
