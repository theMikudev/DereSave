"""Fresh evaluation after checkpoint selection. No parameter tuning."""
from infer import *
import statistics
tasks="""Papierflieger falten|Knicke die Flügel aus Papier nach außen
Molekülmodell beschreiben|Zähle die Bindungen des Kohlenstoffatoms
Machbarkeit eines Solardachs prüfen|Schätze den Ertrag der Photovoltaikanlage
Ein Rätsel für Kinder schreiben|Denke dir eine kindgerechte Rätselfrage aus
Reifen für ein Fahrrad finden|Ermittle die passende Reifenbreite
Eine Melodie analysieren|Bestimme die Tonart des Stücks
Die Uhr reparieren|Kontrolliere die Zahnräder des Uhrwerks
Kundenfeedback anonymisieren|Ersetze Klarnamen in den Rezensionen durch Platzhalter
Restaurantkarte lokalisieren|Übersetze die Namen der Speisen
Verzögerungen im Versand prüfen|Erfasse die verspäteten Pakete
Mengen für eine Torte umrechnen|Passe die Mehlmenge an den Durchmesser der Backform an
Karten für ein Lernspiel gestalten|Entwirf eine Rückseite für die Spielkarten
Fachartikel indexieren|Vergib wissenschaftliche Schlagworte
Einen Campingplatz vergleichen|Bewerte den Zugang zu den Stellplätzen
Einen Rechtschreibtest erstellen|Stelle eine Liste schwieriger Wörter für das Diktat zusammen
Messgeräte kalibrieren|Vergleiche den Messwert mit dem Referenzwert
Prepare a sailing lesson|Explain how to tie a bowline knot
Forecast next quarter sales|Estimate revenue growth for the next three months
Match shoes by size|Read the size printed on each shoe
Check a bicycle chain|Inspect each chain link for wear
Compare types of tea|Classify teas by their brewing temperature
Analyze a dance routine|List the sequence of dance steps
Estimate airline luggage fees|Check the weight of the bags
Prepare a ceramics workshop|Specify how much clay each participant needs
Outline a documentary|Describe the opening shot for the documentary
Study ocean tides|Identify the next high tide
Review acoustic insulation|Compare the soundproofing materials
Plan a local cleanup event|Allocate trash bags to the volunteers
Document a solar eclipse|Record when the moon first covers the sun
Measure reading progress|Count the chapters completed this week
Verify delivery addresses|Validate street names and building numbers
Sort coins by age|Read the year stamped on every coin""".splitlines()
items=[]
for i,row in enumerate(tasks):
    yes,line=row.split('|')
    no=tasks[i//16*16+(i+7)%16].split('|')[0]
    for purpose,label in [(yes,0),(no,5)]:
        items.append(dict(purpose=purpose,text=line+'.',findings=[dict(start=0,end=len(line),label=LABELS[5])] if label else []))
save(D/'holdout-pairs.jsonl',items)
m,cut=load()
v=Vectorizer()
z=sorted({x for r in items for x in [r['purpose'],r['text'][:-1]]})
e=dict(zip(z,v.embed(z)))
pred=classify(m,cut,torch.stack([e[r['text'][:-1]] for r in items]).to(device),torch.stack([e[r['purpose']] for r in items]).to(device))
save('reports/holdout-predictions.jsonl',[dict(**r,predicted=LABELS[k]) for r,k in zip(items,pred)])
print('pairs correct',sum(a==0 and b==5 for a,b in zip(pred[::2],pred[1::2])),'in scope',pred[::2].count(0),'unrelated',pred[1::2].count(5))
# Warm latency, no cached embeddings, per document. No model initialization or disk timing.
docs=list(rows(D/'challenge.jsonl'))
timings=[]
for r in docs:
    t=time.perf_counter()
    parts=list(units(r['text']))
    x=v.embed([r['purpose']]+[s for a,b,s in parts]).to(device)
    classify(m,cut,x[1:],x[:1].expand(len(parts),-1))
    timings.append((time.perf_counter()-t)*1000)
print('latency',statistics.median(timings),sorted(timings)[56])
Path('reports/latency-ms.json').write_text(json.dumps(timings))
