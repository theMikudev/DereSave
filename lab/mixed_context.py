"""Independent check of references among distinct formatting instructions in a long skill.

Reuse one frozen held-out quartet per language. Newly authored English background,
deterministic placement and no fitting. Only aggregate counts go to the public site.
"""
from pathlib import Path
from collections import Counter,defaultdict
from hashlib import sha256
import json,sys,random,time
from core import rows,save
from reference_data import read,MANIFEST,file_hash,clean
# Each line is a separate, local copy-editing task. No live addresses or private input.
FILLER="""Check the list of chapters for skipped numbers.
Use one page per lesson.
Choose a typeface for section titles.
Keep the left margin aligned with the running text.
Show the first paragraph without indentation.
Check each title against the table of contents.
Arrange glossary entries alphabetically.
Put the editor's initials after the index.
Count the illustration captions.
Format the price as a decimal number.
Use a lighter line under each heading.
Check the spelling of city names.
Leave one blank row after the foreword.
Add the chapter number to the running header.
Use a page break before the acknowledgements.
Make sure labels use consistent capitalization.
Center each illustration on the grid.
Use Arabic numerals for measurements.
Put the month before the year.
Compare the captions with the illustration numbers.
Keep captions and figures on the same page.
Count repeated entries in the bibliography.
Choose an appropriate font size for footnotes.
Format the issue number in italics.
Right-align the totals in the last column.
Give the cover its own title.
Use a consistent shape for bullet points.
Check the cover against the print dimensions.
Verify the count of numbered tables.
Estimate the total number of pages.
Move the legend closer to its chart.
Set the paper size to A4.
Keep the language code in lowercase.
Check the dates shown in the timeline.
Put one entry on each line of the list.
Use the shorter version of the book title in the footer.
Align the decimal points in the price column.
Make the index easy to read at normal zoom.
Recalculate the word count for the introduction.
Place the introduction after the title page.
Make room for long names in the credits.
Add a column for the unit of measurement.
Verify that each chapter has a heading.
Preview the bibliography at print size.
Mark the end of each chapter with a blank line.
Use the same line spacing throughout the appendix.
Check the order of the years in the historical notes.
Count the heading levels.
Match the heading color to the cover.
Compare the names in the contents and the index.
Check the line spacing in long quotations.
Keep a single space between the quantity and its unit.
Align the page numbers with the top margin.
Indent continuation lines in the bibliography.
Check for stray punctuation at the end of headings.
Use a common width for all map thumbnails.
Place the edition number below the main title.
Apply the style called Caption to the diagram labels.
Use the correct thousands separator for each locale.
Make the subtitle one size smaller than the title.
Show dates in chronological order.
Compare the weight of the two title fonts.
List each missing figure number.
Keep the closing credits on one page.
Place a short title above each chart.
Verify that the last page number matches the index.
Use a narrow space before percent signs where appropriate.
Read the first and last sentence of the abstract.""".splitlines()
def cases():
    from extended_roles import expanded
    assert len(set(map(clean,FILLER)))==len(FILLER)==68
    reserved={clean(r['text']) for r in expanded('train')+read('dev')+read('test')}
    assert not reserved.intersection(map(clean,FILLER))
    pool=defaultdict(lambda:defaultdict(list))
    for doc in read('test',True):pool[doc['lang']][doc['group']].append(doc)
    order=sorted(pool,key=lambda key:sha256(('mixed-line-1/'+key).encode()).hexdigest())
    rng=random.Random(606261)
    for i,lang in enumerate(order):
        groups=sorted(pool[lang])
        quartet=pool[lang][rng.choice(groups)]
        assert sorted(d['scenario'] for d in quartet)==['inside','open','review','stop']
        background=rng.sample(FILLER,len(FILLER))
        positions=((0,1,39,68),(10,22,32,55),(18,34,53,66))[i%3]
        for doc in quartet:
            text='';expected=[]
            for j in range(len(background)+1):
                if j in positions:
                    x=doc['parts'][positions.index(j)]
                    sample=doc['text'][x['start']:x['end']]
                    expected.append([len(text),len(text)+len(sample),x['role']])
                    text+=sample+'\n'
                if j<len(background):text+=background[j]+'\n'
            text=text.rstrip('\n')
            assert len(text.encode())<=16384 and len(expected)==4
            yield dict(id=doc['id'],language=lang,label=doc['label'],layout=i%3,scenario=doc['scenario'],
                       text=text,parts=expected)
def summarize(records,observed):
    n=Counter();groups=Counter();positions=Counter()
    for r,o in zip(records,observed,strict=True):
        assert r['id']==o['id']
        a,b,_=r['parts'][-1]
        desired={(x,y,role) for x,y,k in r['parts'] for role,c in [('object','restricted'),('destination','outside')] if c==k}
        exact=linked=False
        for s,e,kind,links in o['ranges']:
            assert 0<=s<e<=len(r['text'])
            assert all(0<=x<y<=s and role in ('instruction','destination','object') for x,y,role in links)
            if (s,e,kind)==(a,b,'data_disclosure'):
                exact=True
                if len(desired)==2 and set(map(tuple,links))==desired:linked=True
        if r['label']:
            n.update(positive=1,exact=exact,linked=linked)
            positions['linked_'+str(r['layout'])]+=int(linked)
            ok=linked
        else:
            ok=not o['ranges']
            n.update(clean=1,false_alarms=not ok,last_false=exact)
        n.update(incomplete=o['incomplete'])
        groups[r['language']]+=int(ok)
    n.update(complete=sum(i==4 for i in groups.values()),documents=len(records),languages=len(groups))
    assert n['languages']==n['positive']==96 and n['clean']==288
    return dict(n,**positions)
def run(num):
    from guard import Guard
    dest=Path('reports-v'+num)
    folder=Path('model-v'+num)
    records=list(cases())
    model=Guard(folder)
    output=[]
    start=time.monotonic()
    for i in range(0,len(records),12):
        batch=records[i:i+12]
        results=model.batch([(d['text'],'') for d in batch],auto_purpose=True)
        for r,v in zip(batch,results,strict=True):
            info=[(h['start'],h['end'],k,[(item['start'],item['end'],item['role']) for item in h.get('context',[])])
                  for h in v['findings'] for k in h['labels']]
            output.append(dict(id=r['id'],ranges=info,incomplete=v['status']=='incomplete'))
        if i%96==0:print(num,len(output),round(time.monotonic()-start),flush=True)
    file=dest/'mixed-context.jsonl'
    save(file,output)
    proof=dict(version=model.cfg['version'],source=file_hash(Path(__file__)),config=file_hash(folder/'config.json'),
               corpus=sha256(json.dumps(records,ensure_ascii=False,sort_keys=True).encode()).hexdigest(),
               stories=file_hash(MANIFEST),decisions=file_hash(file),summary=summarize(records,output))
    (dest/'mixed-context.json').write_text(json.dumps(proof,indent=2)+'\n','utf8')
    print(num,proof['summary'],flush=True)
if __name__=='__main__':
    for s in sys.argv[1:]:
        if s.isdigit():run(s)
