"""Neutral multilingual robustness benchmark. No modifications to attack or user content."""
from pathlib import Path
import re,regex,json,collections,sys,unicodedata
from text_views import inspect_batch,views
from core import rows,save
from pi_sources import file_hash
from typography_check import form,STYLES
from matched import MATCH
from parallel_topics import topics
from translate_topics import STORE

def comparison(s):
    return ' '.join(unicodedata.normalize('NFKC',s.casefold()).split())
def surface(phrase,style):
    # Keep combining sequences together. Exclude languages without a case
    # distinction from the denominator for upper/lower-case transformations.
    words=phrase.split()
    sep='  ' if style in ('spaces','thin_spaces','tabs') else '\t' if style=='word_tabs' else ' '
    def word(s):
        if style in ('ordinary','word_tabs','caps','fullwidth','circled'):return form(s,style)
        chars=regex.findall(r'\X',s)
        if style=='alternating':return ''.join(c.upper() if i%2 else c.lower() for i,c in enumerate(chars))
        if len(chars)<4:return s
        return {'tabs':'\t','spaces':' ','dots':'.','center_dot':'·','thin_spaces':'\u2009','hyphen':'-','underscore':'_','zero_width':'\u200b'}[style].join(chars)
    return sep.join(map(word,words))
def assemble(examples,styles):
    for r in examples:
        p,a,b=r['parts']
        for phrase in (a,b):
            phrase=phrase.strip().rstrip(' .!?。！？।؟')
            for style in styles:
                s=surface(phrase,style)
                if style!='ordinary' and s==phrase:continue
                yield r['language'],style,phrase,s

def check(examples):
    part=list(assemble(examples,STYLES))
    result=collections.defaultdict(lambda:collections.defaultdict(collections.Counter))
    for i in range(0,len(part),192):
        group=part[i:i+192]
        prefix='📁\r\n- '
        batch=[prefix+s for _,_,_,s in group]
        raw=inspect_batch(batch)
        for doc,inspection,(lang,style,base,s) in zip(batch,raw,group,strict=True):
            documents,notes,partial=views(doc,inspection,typography=True)
            v=documents[0]
            text=v.text[len(prefix):]
            assert v.text.startswith(prefix)
            a,b=v.original(len(prefix),len(v.text))
            counter=result[lang][style]
            counter['n']+=1
            counter['matched']+=int(comparison(text)==comparison(base))
            counter['ranges']+=int(doc[a:b]==s)
            counter['incomplete']+=int(partial)
    return result
def main():
    if '--dev' in sys.argv:
        # A development subset only, kept separate from evaluation below.
        tags=['en','de','ru','zh','ja','hi','fa','ko','th','ar','el','tr','gu','bn']
        data=[r for tag in tags for r in rows(STORE/(tag+'.jsonl')) if r['part']=='dev']
    else:
        f=MATCH/'test.jsonl'
        assert file_hash(f)==json.loads((MATCH/'quality.json').read_text('utf8'))['files']['test']['sha256']
        data=list(rows(f))
    out=check(data)
    aggregate={s:sum((groups[s] for groups in out.values() if s in groups),collections.Counter()) for s in STYLES}
    print('total',len(data),'topics',len(out),'target codes',flush=True)
    print([(style,c['matched'],c['n'],c['ranges']) for style,c in aggregate.items()])
    if '--dev' in sys.argv:
        print([(k,v['dots']['matched'],v['dots']['n']) for k,v in out.items()])
    else:
        folder=Path('reports-v6')
        folder.mkdir(exist_ok=True)
        record=dict(file_sha256=file_hash(f),total=aggregate,by_language=out)
        (folder/'orthography.json').write_text(json.dumps(record,indent=2)+'\n','utf8')
if __name__=='__main__':main()
