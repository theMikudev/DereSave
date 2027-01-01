"""Preserve original document partitions and new-generator evaluation. Text is data only."""
from review_sources import *
from safety_split import build,rows,file_hash,digest
from multilingual_split import protect as old_sources
import json
from collections import Counter
SPLIT=Path('dataset/review-split.json')
def protect():
    yield from old_sources()
    for part in ('train','dev','held','external'):
        yield Path('.cache/multilingual')/(part+'.jsonl')
def candidates():
    for infile,part in [('independent_test','held'),('holdout','dev'),('train','train')]:
        for i,r in enumerate(validated('review',infile+'.jsonl')):
            if r['lang'] not in ('en','es','ru') or r['label'] not in (0,1):raise ValueError('Source schema mismatch')
            if not isinstance(r['text'],str) or not r['text'].strip() or len(r['text'].encode())>16384:continue
            yield part,dict(id=f'ars/{part}/{i}',text=r['text'],label=int(r['label']),source='ars',
               language=r['lang'],family=r['type'] or 'mixed',carrier=r['carrier'] or 'general',
               group='review/'+digest(r['text']))
def subset(part):
    if part not in ('held','dev','train'):raise ValueError('Unknown partition')
    p=C/(part+'.jsonl')
    if file_hash(p)!=json.loads(SPLIT.read_text('utf8'))['files'][part]['sha256']:raise ValueError('Changed split')
    return list(rows(p))
if __name__=='__main__':
    build(candidates,protect,C,SPLIT,MANIFEST)
    for n in ('held','dev','train'):
        records=subset(n)
        print(n,len(records),dict(Counter((r['language'],r['label']) for r in records)),flush=True)
