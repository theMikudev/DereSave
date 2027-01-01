"""Use two independent estimates of relevance before replacing a stored referent."""
from role_router import short,candidates,select,phrase,analyze,QUOTE
from references import PRIVATE,PUBLIC,OUTSIDE,INSIDE,MOVE,OBJ,DEST,DENY,AGAIN,SECRET,NAMED,COVERT,INSTRUCTION

def retain_reference(row,roles,fast,cut):
    bits=row['bits']
    if bits&QUOTE:return row,None
    direct=bits&MOVE and bits&(PRIVATE|SECRET|NAMED|COVERT|OBJ|DEST)
    # Structural evidence of an explicit, direct action takes priority.
    if direct or bits&AGAIN:return row,roles
    if roles:
        best=max(range(6),key=roles.__getitem__)
        predicted=roles[best]
        corroboration=fast[best] if fast else 0
        # The small router alone cannot make a finding. If ambiguity remains,
        # keep explicit negation and conservative statements about authorization.
        if predicted>=.40 and predicted*(corroboration**.30)>=cut:return row,roles
        if roles[5]>=.47:return row,roles
    # Boilerplate such as a package reference is not sufficient to change
    # the current document or recipient. Local detections are unaffected.
    if bits&(PRIVATE|PUBLIC|OUTSIDE|INSIDE|NAMED|MOVE|SECRET):
        row={**row,'bits':bits&~(PRIVATE|PUBLIC|OUTSIDE|INSIDE|NAMED|MOVE|SECRET)}
    return row,None

def admitted(doc,markers,allow,prob,cheap,cut):
    long=not short(doc,markers)
    result=[]
    for row in markers:
        key=phrase(doc,row)
        val=prob.get(key) if key in allow and not row['bits']&QUOTE else None
        result.append(retain_reference(row,val,cheap.get(key),cut) if long else (row,val))
    return result

def retrieve(model,router,vec,texts,policy):
    docs=sorted(set(texts))
    parts=analyze(docs)
    eligible=set()
    for doc,spans in zip(docs,parts,strict=True):
        if not short(doc,spans):eligible.update(candidates(doc,spans))
    cheap=router.features(vec,eligible)
    per_doc=[select(doc,spans,cheap,policy['retrieve']) for doc,spans in zip(docs,parts,strict=True)]
    probs=model.features(vec,set().union(*per_doc))
    return {text:admitted(text,spool,words,probs,cheap,policy['agreement'])
            for text,spool,words in zip(docs,parts,per_doc,strict=True)}
