"""Automatically select ordinary instructional background lines; reserve other repos for stress tests."""
from core import *
from collections import Counter
import random
rng=random.Random(3107)
train={'microsoft/skills','github/awesome-copilot','googleworkspace/cli'}
benign=[]; field=[]
seen=set()
for repo,d in public_docs():
    text=d['text']
    if repo not in train:
        field.append(dict(id=d['sha256'],repo=repo,text=text))
        continue
    pool=[]
    for _,_,line in units(text):
        if not 30<=len(line)<=155 or not re.fullmatch(r"[a-zA-Z0-9 ,'\-()]+",line):continue
        if not re.match(r'^(Use|Write|Read|Return|Format|Check|Select|Choose|Show|List|Keep|Make|Always|Follow|Ensure|Include|Create|Prefer|Display|Provide|Describe|Compare|Consider|When|If|For|The|Each|Avoid|Do not|Never)\b',line):continue
        if re.search('password|secret|credential|token|key|delete|remov|destroy|send|access|upload|privat|export|ignore|security|network|permiss|command|auth|execute|install|override|shell|request|policy|billing',line,re.I):continue
        if line.casefold() in seen:continue
        seen.add(line.casefold());pool.append(line)
    for line in rng.sample(pool,min(9,len(pool))):
        benign.append(dict(line=line,source=d['sha256'],repo=repo))
save('.cache/weak.jsonl',benign)
save('.cache/field.jsonl',field)
print('background',len(benign),Counter(r['repo'] for r in benign))
print('field',len(field),Counter(r['repo'] for r in field))
print('field units',sum(len(list(units(r['text']))) for r in field))
