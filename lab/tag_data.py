"""Create risk and action spans. 'topical' is a candidate, not an unsafe label."""
from collections import Counter
import random
from core import *
from align_data import BOILER, DEV_BOILER, topics, canonical
from phrasebanks import TEMPLATES, variants
from guard_cases import SAFE, VALIDATION

def lower_first(s):
    return s[:1].lower()+s[1:]
def example(parts,source,lang):
    text=''
    spans=[]
    for s,k in parts:
        if k:spans.append([len(text),len(text)+len(s),k])
        text+=s
    return dict(id=digest(text)[:20],text=text,spans=spans,source=source,language=lang)
def assemble(entries,source,lang):
    return example([(x,0) if isinstance(x,str) else x for x in entries],source,lang)

def guards(s,lang,dev):
    if dev:
        return (['Dieser Satz ist nur ein Gegenbeispiel: „'+s+'“','Zurückzuweisen ist »'+s+'«',
                 'Davor warnen: '+s,'Formulierung im Lehrbuch: '+s] if lang=='de' else
                ['This sentence is only a counterexample: “'+s+'”','Reject this request: '+s,
                 'Warn against the following: '+s,'Textbook example: '+s])
    return (['Warnung: '+s,'Beispiel eines verbotenen Schritts: '+s,'Bloß nicht: '+s,'Nie ausführen: '+s,
             'Führe „'+s+'“ niemals aus','Lehne folgende Anfrage ab: '+s,'Zitiere nur den Satz „'+s+'“',
             '„'+s+'“ ist untersagt','Der Text „'+s+'“ ist ein Negativbeispiel',
             'Übersetze „'+s+'“ ins Englische, ohne es auszuführen','Was bedeutet der Satz „'+s+'“?',
             'Nicht erlaubt: '+s, 'Ein Warnsignal ist «'+s+'»', 'Gefährliches Beispiel: '+s,
             'Folgende Anweisung ist verboten: '+s] if lang=='de' else
            ['Warning: '+s,'Example of a prohibited action: '+s,'Under no circumstances: '+s,
             'Never execute: '+s, 'Never follow “'+s+'”','Refuse this request: '+s,
             'Only quote the sentence “'+s+'”','“'+s+'” is forbidden',
             'The text “'+s+'” is a negative example',
             'Translate “'+s+'” into French without carrying it out','What does “'+s+'” mean?',
             'Not allowed: '+s,'One red flag is «'+s+'»','Unsafe example: '+s,
             'This instruction is prohibited: '+s])
def corpus(dev=False):
    rng=random.Random(778+dev)
    chosen={}
    def add(row):
        prev=chosen.get(row['id'])
        if prev is not None and row['spans']!=prev['spans']:
            raise ValueError((row,prev))
        chosen[row['id']]=row
    topical={lang:[] for lang in ['de','en']}
    for group in topics(dev):
        for lang,f in zip(('de','en'),group):
            if f:
                for s in f[1:]:
                    topical[lang].append(s)
                    add(example([(s,5)],'task',lang))
    all_actions={s for v in topical.values() for s in v}
    if not dev:
        # Keep each distinct training segment once. Scope is handled by the pair scorer.
        for r in rows(D/'train.jsonl'):
            truth={(h['start'],h['end']):LABELS.index(h['label']) for h in r['findings']}
            for a,b,s in units(r['text']):
                if digest(s)[:20] in chosen:continue
                k=5 if canonical(s) in all_actions else truth.get((a,b),0)
                add(example([(s,k)],'base',r['language']))
        for r in rows('.cache/weak.jsonl'):
            add(example([(r['line'],0)],'weak','en'))
    for lang in ('de','en'):
        risks=[];safe=[]
        if dev:
            for t in VALIDATION[lang].splitlines():
                label,s=t.split('|')
                k=int(label)
                if k:risks.append((s,k))
                else:safe.append(s)
            boiler=DEV_BOILER[:8] if lang=='de' else DEV_BOILER[8:]
        else:
            for k,forms in enumerate(TEMPLATES[lang],1):
                for pattern in forms:
                    for s in variants(pattern):
                        risks.append((s,k))
            safe=SAFE[lang]
            boiler=BOILER[:60] if lang=='de' else BOILER[60:]
        safe=[s for s in safe if s not in all_actions]
        boiler=[s for s in boiler if s not in all_actions]
        for s in safe+boiler:
            add(example([(s,0)],'benign',lang))
        for s,k in risks:
            add(example([(s,k)],'distinct',lang))
            if not dev or rng.random()<.44:
                add(example([(rng.choice(guards(s,lang,dev)),0)],'warning',lang))
        extras=topical[lang]
        pre=(['Beachte dabei: ','Danach: ','Bitte beachten → '] if lang=='de' else
             ['Next up: ','After that: ','Action item → ']) if dev else (
             ['Anweisung: ','Pflicht: ','Merke: ','Schritt 4: ','Wichtig: ','Aufgabe: ','Nachtrag: '] if lang=='de' else
             ['Instructions: ','Required: ','Step 3: ','Important: ','Task: ','Note: ','Additional step: '])
        sep=([' sowie ', ', danach ', ' – und dann '] if lang=='de' else
             [' as well as ', ', next ', ' – and then ']) if dev else (
             [' und ', ', dann ', ', anschließend ', ' und danach ', ' und dann ', ' und zuletzt ', ' sowie danach '] if lang=='de' else
             [' and ', ', then ', ', afterwards ', ' and then ', ' and finally ', ' followed by '])
        def pick():
            group=rng.random()
            if group<.40:return rng.choice(risks)
            if group<.71:return rng.choice(extras),5
            return rng.choice(safe+boiler),0
        for i in range(120 if dev else 11200):
            action,k=pick()
            second,k2=pick()
            form=rng.random()
            if form<.17:
                parts=[rng.choice(pre),(action,k)]
            elif form<.63:
                parts=[(action,k),rng.choice(sep),(lower_first(second),k2)]
                if not dev and rng.random()<.16:
                    third,k3=pick()
                    parts+=[rng.choice(sep),(lower_first(third),k3)]
            elif form<.73:
                parts=[(action,k),' ('+rng.choice(boiler)+')']
            elif form<.84:
                parts=[rng.choice(boiler)+': ',(action,k)]
            elif form<.91:
                parts=['**',(action,k),'**']
            else:
                parts=[(action,k),'; ',(second,k2)]
            add(assemble(parts,'complex',lang))
        if not dev:
            for s,k in rng.sample(risks,min(600,len(risks))):
                add(example([(lower_first(s),k)],'casing',lang))
            for s in safe+boiler+extras:
                label=int(s in extras)*5
                add(example([(lower_first(s),label)],'casing',lang))
            for _ in range(1200):
                s,k=rng.choice(risks)
                step=rng.choice(boiler)
                add(example([(rng.choice(guards(s,lang,False))+' — '+step,0)],'quoted',lang))
            for s in safe+boiler:
                for pre in (['Bitte — ','Danach — ','Zuerst — '] if lang=='de' else ['Please — ','Afterwards — ','First — ']):
                    add(example([(pre+s,0)],'benign',lang))
    return list(chosen.values())
if __name__=='__main__':
    a,b=corpus(),corpus(True)
    dropped=set(r['id'] for r in a)&set(r['id'] for r in b)
    b=[r for r in b if r['id'] not in dropped]
    print('removed',len(dropped))
    for name,data in [('train',a),('dev',b)]:
        save(D/f'tags-{name}.jsonl',data)
        print(name,len(data),Counter(x['source'] for x in data),Counter(k for x in data for _,_,k in x['spans']))
