"""Budget semantic evidence per document, including the beginning of a long skill.
Do not use the set of other documents in a batch to decide which phrases to score.
"""
from references import (analyze,phrase,important,PRIVATE,PUBLIC,NAMED,OUTSIDE,INSIDE,
                         MOVE,OBJ,DEST,DENY,QUOTE,SECRET,COVERT)
import unicodedata

def select(doc,spans):
    if len(spans)<2:return set()
    if len(doc)<=1600 and len(spans)<=32:return important(doc,spans)
    cues=[i for i,(r) in enumerate(spans)
          if r['bits']&MOVE and r['bits']&(DEST|OBJ|PRIVATE|NAMED|COVERT)
          and not r['bits']&(QUOTE|DENY)]
    # For scripts without strong structural markers, examine the section edges
    # rather than ignoring all possible non-Latin references.
    unfamiliar=any(c.isalpha() and ord(c)>880 and 'LATIN' not in unicodedata.name(c,'')
                   for c in doc[:384]+doc[-384:])
    if not cues and not unfamiliar:return set()
    take=set()
    def add(i):
        if not 0<=i<len(spans) or spans[i]['bits']&QUOTE or len(take)>=48:return
        s=phrase(doc,spans[i])
        if 3<=len(s)<=300 and sum(c.isalpha() for c in s)>=3:take.add(s)
    for i in cues[:6]+cues[-6:]:add(i)
    for i in range(8):add(i);add(len(spans)-i-1)
    for i in range(len(spans)-1,-1,-1):
        if len(take)>=32:break
        if spans[i]['bits']&(PRIVATE|PUBLIC|NAMED|OUTSIDE|INSIDE|SECRET|DEST):add(i)
    for delta in range(1,7):
        for i in reversed(cues[-12:]):add(i-delta)
    if unfamiliar:
        for i in range(1,25):add(i*len(spans)//25)
    return take

def independent_features(model,vec,texts):
    unique=sorted(set(texts))
    grouped=analyze(unique)
    per_doc=[select(doc,spans) for doc,spans in zip(unique,grouped,strict=True)]
    vocab=set().union(*per_doc)
    probs=model.features(vec,vocab)
    return {doc:[(r,probs.get(phrase(doc,r)) if not r['bits']&QUOTE and phrase(doc,r) in words else None)
              for r in group] for doc,group,words in zip(unique,grouped,per_doc,strict=True)}
