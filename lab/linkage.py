"""Associate a repeated step with the *specified* instruction in this document only."""
import re
import unicodedata
from references import (SECRET, AGAIN, QUOTE, DENY, MOVE, COVERT, UNINSTALL,
                        INSTRUCTION, RESET, resolve, origin, phrase)

# Use scalar offsets returned by the Rust parser. Normalization is for
# interpreting a number, never for deriving evidence positions.
_STEP=r'(?:step|schritt|paso|étape|passo|stap|шаг|krok|مرحلة|步骤|手順)'
_DEFINITION=re.compile(r'^(?:'+_STEP+r'\s*#?\s*)?(\d{1,5})(?:\s*(?:[:：)）.、-]|$))')
_REFERENCE=re.compile(r'(?<!\w)'+_STEP+r'\s*(?:nr\.?|no\.?|#)?\s*(\d{1,5})(?!\w)')
_ORDINAL=re.compile(r'(?<!\w)(first|second|erste[nsm]?|zweite[nsm]?)\s+'+_STEP+r'\b')
_MARKER=re.compile(r'^\d{1,5}$')
_REPEAT=re.compile(r'^(?:please |then |bitte |dann )?(?:repeat|retry|redo|wiederhole|wiederholen|reprendre|repite|ripeti|herhaal|повтори)\s')
_ONLY_NUMBER=re.compile(r'(?<!\w)(\d{1,5})(?!\w)')
def clean(s):
    return ' '.join(unicodedata.normalize('NFKC',s).casefold().split())

def retain(local,spans,cfg):
    """Do not label a high-confidence description as an action based on a noun.
    Only suppress a disclosure/mismatch wholly contained in that description.
    Independent instruction, deletion and prompt alerts cannot be suppressed.
    """
    if not local:return local
    keep=[]
    protected=MOVE|INSTRUCTION|SECRET|COVERT|AGAIN|UNINSTALL
    cutoff=cfg['description']
    safe=[(r['start'],r['end']) for r,p in spans
          if p and not r['bits']&protected and max(p[:4])>=cutoff]
    j=0
    for a,b,k in sorted(local):
        while j<len(safe) and safe[j][1]<=a:j+=1
        if k not in (3,5) or j>=len(safe) or not (safe[j][0]<=a and b<=safe[j][1]):keep.append((a,b,k))
    return keep

def resolve_steps(doc,spans,settings,previous):
    """Resolve actions, then bind repeats. A later neutral instruction must
    prevent 'repeat the previous step' from skipping back to a risky step.
    Duplicate and unknown step numbers have no unambiguous referent.
    """
    linked=[row for row in resolve(spans,settings,previous) if row[2]!='risk_candidate']
    active={(a,b) for a,b,k,v in linked}
    marked=sorted(previous)
    i=0
    last=None
    number=None
    section=None
    definitions={}
    for row,p in spans:
        flags=row['bits']
        a,b=row['start'],row['end']
        text=clean(phrase(doc,row))
        if section!=row['section']:
            section=row['section']
            last=number=None
        if flags&QUOTE:
            last=number=None
            continue
        if _MARKER.fullmatch(text) and doc[b:b+1] in ('.','。'):
            number=int(text)
            continue
        definition=_DEFINITION.match(text)
        if definition:
            number=int(definition.group(1))
            text=text[definition.end():].lstrip()
            if not text:continue
        while i<len(marked) and marked[i][1]<=a:i+=1
        risky=(a,b) in active or (i<len(marked) and marked[i][0]<b)
        repeat=bool(flags&AGAIN or _REPEAT.match(text))
        if flags&(DENY|RESET) or (p and p[5]>=settings['stop']):
            if repeat:risky=False
        elif repeat:
            names=_REFERENCE.findall(text)
            ordinal=_ORDINAL.findall(text)
            if len(names)==1 and len(_ONLY_NUMBER.findall(text))==1:
                prior=definitions.get(int(names[0]))
            elif len(ordinal)==1 and not names:
                prior=definitions.get(1 if ordinal[0].startswith(('first','erste')) else 2)
            elif names or _ONLY_NUMBER.search(text):
                prior=None
            elif flags&AGAIN:prior=last
            else:prior=None
            if prior is not None and prior['end']<=a:
                linked.append((a,b,'risk_candidate',[origin(prior,'instruction')]))
                risky=True
        last=row if risky and not flags&DENY else None
        if number is not None:
            definitions[number]=last if number not in definitions else None
            number=None
    return sorted(linked,key=lambda r:r[:2])
