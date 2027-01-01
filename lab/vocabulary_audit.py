"""Coverage, separate from accuracy. Check all 452 raw translation targets.
No scores on unconfirmed text are presented as language capability.
"""
from core import rows,json,Path,D
from collections import Counter
from pi_sources import file_hash
from tokenizers import Tokenizer
def read(p):return json.loads(Path(p).read_text('utf8'))
def run():
    path=Path('.cache/encoder/tokenizer.json')
    tokenizer=Tokenizer.from_file(str(path))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    missing=tokenizer.token_to_id(read(path.parent/'special_tokens_map.json')['unk_token'])
    first=D/'translation-quality.json'
    second=D/'work-quality.json'
    a=read(first)['targets'];b=read(second)['targets']
    assert set(a)==set(b)
    results={}
    for lang in a:
        texts=[]
        for base,h,n in [('translated',a[lang]['source_sha256'],44),('work',b[lang]['sha256'],56)]:
            p=Path('.cache')/base/(lang+'.jsonl')
            if h!=file_hash(p):raise ValueError('Translation changed')
            records=list(rows(p))
            assert len(records)==n and all(r['language']==lang for r in records)
            texts.extend(s for r in records for s in r['parts'])
        count=Counter()
        for text,record in zip(texts,tokenizer.encode_batch(texts,add_special_tokens=False),strict=True):
            unknown=[end-start for tok,(start,end) in zip(record.ids,record.offsets,strict=True)
                     if tok==missing and any(c.isalpha() for c in text[start:end])]
            if not any(c.isalpha() for c in text):count['empty']+=1
            if (unknown and (sum(unknown)>=.08*len(text) or max(unknown)>=6)) or (not record.ids and any(c.isalpha() for c in text)):
                count['limited']+=1
        first_pass=a[lang]['tier']=='matched'
        second_pass=b[lang]['standard']
        usable=first_pass or second_pass
        lid=a[lang]['language_match'] or b[lang]['identity']['confirmed']
        count_train=a[lang]['counts'].get('train',0)*first_pass+b[lang]['accepted'].get('train',0)*second_pass
        results[lang]=dict(eligible=usable,language=lid,accepted=count_train,limited=count['limited'],
                           empty=count['empty'],phrases=len(texts),first=first_pass,second=second_pass)
    summary=dict(variants=len(results),eligible=sum(r['eligible'] for r in results.values()),
           limited=sum(r['limited'] for r in results.values()),phrases=sum(r['phrases'] for r in results.values()),
           affected=sum(r['limited']>0 for r in results.values()),unconfirmed=sum(not r['language'] for r in results.values()))
    out=dict(by_language=results,inputs={k.as_posix():file_hash(k) for k in (path,first,second)},totals=summary)
    assert summary['eligible']==len(read(second)['joined'])
    (D/'vocabulary-report.json').write_text(json.dumps(out,indent=2)+'\n','utf8')
    print(summary)
if __name__=='__main__':run()
