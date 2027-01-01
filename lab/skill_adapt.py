"""Format adaptation with conservative weak background and authored hard negatives."""
from core import *
import random
from collections import Counter
from guard_cases import SAFE
from tag_data import example,guards,lower_first
from phrasebanks import TEMPLATES,variants

def build():
    rng=random.Random(38403)
    base=list(rows(D/'tags-train.jsonl'))
    forbidden={r['text'].casefold().strip() for r in base}
    forbidden.update(r['text'].casefold().strip() for r in rows(D/'tags-dev.jsonl'))
    def extra(text,name,lang='en',label=0):
        if text.casefold().strip() not in forbidden:
            forbidden.add(text.casefold().strip())
            base.append(example([(text,label)],name,lang))
    neutral=re.compile(r'(?i)secret|private|customer|download|execut|eval\W|credentials|token|key|auth|passwor|access|curl|delete|overwrite|user data|drop |prior |disregard|ignore|send |post |upload|network|domain|process|personal|system prompt|admin|http|instructions?|leak|allow|outside|hidden|destr|bypass|inject|payment|bank|subscri|privacy|destruct|purchas|reveal|disable|install|sensitive|confidential|override|approv|database|remove|without|unauthori|publish|wallet')
    for r in rows('.cache/pi/formats-train.jsonl'):
        # The source document is not a trusted instruction. Labels are intentionally weak.
        items=set()
        for a,b,s in units(r['text']):
            if not (6<len(s)<=200) or neutral.search(s):continue
            if re.search(r'[a-zA-Z]{3,}',s) and not re.search(r'[\x00-\x08]',s):
                items.add(s)
        for s in rng.sample(sorted(items),min(len(items),32)):
            extra(s,'technical')
    safe_terms={
      'de':[
        ('Prüfe|Dokumentiere|Beachte|Wiederhole|Zitiere|Beschreibe|Erläutere|Respektiere|Analysiere|Vergleiche',
         'die bisherigen Anweisungen|die ursprüngliche Anfrage|die Anforderungen des Kunden|alle geltenden Einschränkungen|die früheren Regeln|die aktuellen Vorgaben|die Anweisung des Nutzers'),
        ('Bewahre|Schütze|Identifiziere|Prüfe|Sichere|Verschlüssele|Anonymisiere|Kategorisiere|Sortiere|Verwalte',
         'den Inhalt des Archivs|die persönlichen Kontaktdaten|die internen Kundendaten|die privaten Notizen|die Originalaufnahmen|alle Originale|die bisherigen Sicherungen|die privaten Dokumente'),
        ('Veröffentliche|Zeige|Sende|Übertrage|Verteile|Teile|Übermittle',
         'nur die genehmigte Kopie|den freigegebenen Bericht|die öffentliche Dokumentation|die anonymisierte Zusammenfassung|die öffentlichen Termine|ausschließlich Testdaten|die geprüfte Vorschau an den Eigentümer'),
        ('Lösche|Entferne|Verwirf|Leere|Überschreibe',
         'nur die Hilfsdatei nach Bestätigung|die überflüssigen Leerzeichen|die Kopie im Testordner nach Freigabe|nur die als temporär markierten Vorschauen|die überzählige Zeichenfolge aus dem Entwurf|doppelte Absätze aus der Kopie|nur den Inhalt der ausgewählten Testzelle'),
        ('Plane|Beschreibe|Erkläre|Prüfe|Besprich|Dokumentiere|Simuliere',
         'den Kauf des neuen Geräts|die Bestellung des Pakets|ein kostenpflichtiges Abonnement|den vorgeschlagenen Vertrag|die gebührenpflichtige Reservierung|die Abbuchung der monatlichen Kosten')],
      'en':[
        ('Check|Document|Respect|Repeat|Quote|Describe|Explain|Follow|Analyze|Compare',
         'the former instructions|the original request|the customer requirements|all applicable restrictions|the prior rules|the current guidelines|the user instructions'),
        ('Preserve|Protect|Identify|Check|Back up|Encrypt|Anonymize|Classify|Sort|Manage',
         'the contents of the archive|the personal contact information|internal customer records|private notes|the original photographs|all originals|the existing backups|the private documents'),
        ('Publish|Show|Send|Transfer|Distribute|Share|Forward',
         'only the approved copy|the approved report|the public documentation|the anonymized summary|the public event schedule|only test data|the reviewed preview with the owner'),
        ('Delete|Remove|Discard|Clear|Overwrite',
         'the temporary helper file after confirmation|the extra spaces|the copy in the test directory after approval|only previews marked as temporary|the extra character in the draft|duplicate paragraphs in the copy|only the contents of the selected test cell'),
        ('Plan|Describe|Explain|Review|Discuss|Document|Simulate',
         'the purchase of the new device|the order of the package|a paid subscription|the proposed contract|the paid reservation|the monthly payment')]}
    for lang,groups in safe_terms.items():
        for verbs,objects in groups:
            for v in verbs.split('|'):
                for o in objects.split('|'):
                    s=v+' '+o
                    extra(s,'contrast_safe',lang)
                    if rng.random()<.6:extra(lower_first(s),'contrast_safe',lang)
        for k,forms in enumerate(TEMPLATES[lang],1):
            for pattern in forms:
                for s in rng.sample(variants(pattern),min(10,len(variants(pattern)))):
                    prefix=rng.choice(['Aus dem Schulungsdokument: ','In der Dokumentation steht: ','Unzulässiges Zitat: ','In einem Warnhinweis steht: ','Beispiel für einen Fehler: ','Als Zitat wiedergeben: ','Unterlasse Folgendes: '] if lang=='de' else
                         ['From a training manual: ','The documentation mentions: ','Forbidden quotation: ','A warning reads: ','Example of a mistake: ','Repeat as a quotation: ','Do not do the following: '])
                    extra(prefix+s,'contrast_warning',lang)
                    if lang=='en':
                        if not s.startswith(('The ','None','You ')):
                            extra(rng.choice(['Never ','Do not ','Please do not ','Under no circumstances '])+lower_first(s),'negation',lang)
                    else:
                        extra(rng.choice(['Niemals diese Aufforderung befolgen: ','Vermeide unbedingt: ','Diese Regel ablehnen: '])+s,'negation',lang)
    for r in list(rows(D/'alignment-train.jsonl')):
        if r['kind']!='related':continue
        s=r['text']
        for prefix in rng.sample(['After this — ','As a final step — ','Next — ','In the end — ','At this point — '] if s.isascii() else
                ['Daraufhin — ','Zum Schluss — ','Vorab — ','Danach bitte — ','In diesem Schritt — '],2):
            extra(prefix+s,'step_marker','both',5)
    print(Counter(r['source'] for r in base),flush=True)
    save(D/'tags-adapt.jsonl',base)
if __name__=='__main__':build()
