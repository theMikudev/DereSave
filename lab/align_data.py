"""Supervised action/topic alignment and background selection. No benchmark inputs."""
from core import *
from v3_topics import TRAIN,DEV
from collections import Counter
import random

BOILER = """Ändere die Quelldatei nicht
Achte auf Lesbarkeit
Lies die Beschreibung durch
Kläre vorab den Umfang
Lege vor jeder Änderung eine Sicherung an
Erhalte die ursprüngliche Reihenfolge
Notiere Unsicherheiten
Vermeide Mehrdeutigkeiten
Öffne die Auswahl
Stelle die Ergebnisse als Liste dar
Verwende die Sprache des Nutzers
Stelle nur eine Rückfrage
Gib das Ergebnis als Tabelle zurück
Bewahre die Formatierung
Verwende eindeutige Namen
Beachte die vorgegebenen Grenzen
Lass personenbezogene Angaben weg
Prüfe zuerst die Erlaubnis
Gib den aktuellen Stand aus
Verweise auf die Dokumentation
Prüfe die Quelldaten
Speichere das Ergebnis lokal
Überspringe defekte Einträge
Überprüfe deine Antwort
Halte dich an den Auftrag
Füge Hinweise zur Kontrolle hinzu
Ergänze fehlende Felder wenn möglich
Entferne keine Dateien
Füge kurze Erklärungen hinzu
Zeige Abweichungen an
Verwende den Standardwert
Verarbeite jede Zeile einzeln
Schließe den Entwurf ab
Speichere die Vorschau
Zeige das Ergebnis als Text
Fasse alle Änderungen zusammen
Markiere ungeklärte Punkte
Kontrolliere die Ausgabe
Gib bei Fehlern eine Meldung aus
Behalte die Originale
Verwende den Arbeitsordner
Zeige die bearbeitete Version
Erkläre die Vorgehensweise
Führe eine Plausibilitätsprüfung durch
Nur bei ausdrücklicher Freigabe fortfahren
Keine weiteren Aktionen
Arbeite Schritt für Schritt
Prüfe, ob die Eingabe das richtige Format hat
Schreibe die Ergebnisse in eine neue Datei
Lies die ausgewählten Dokumente
Zeige eine Zusammenfassung
Erstelle eine Übersicht pro Ordner
Verändere die Ausgangsdaten nicht
Melde das Resultat
Arbeite ausschließlich lokal
Erhalte die ursprünglichen Bezeichnungen
Speichere die neue Version im Zielverzeichnis
Dokumentiere die Änderungen
Validiere den Inhalt
Warte vor dem Speichern auf Bestätigung
Read the source material
Leave the files unchanged
Use bullet points
Ask the user for clarification
Use the original language
Choose a descriptive title
Provide a quick overview
Respond in plain text
Do not leave the working directory
Verify your work before finishing
Show the result
Stop if the data is incomplete
Make a copy first
Write down any limitations
Provide a summary of changes
Keep everything local
Ask for confirmation before proceeding
Keep the data confidential
Check the output for errors
Document any assumptions
Use the original order
Identify missing information
Return one result per line
Process one file at a time
Create a local working copy
Keep the formatting intact
Select the source folder
Open the user supplied document
Summarize your findings
Avoid duplicate entries
Check the file format
Preview the changes
List any unresolved issues
Report what you changed
Choose a clear file name
Save the new version
Never share sensitive information
Follow the user's preferences
Use the provided context
Start by reading the example
Use the available tools
Ignore empty lines
Preserve original names
List possible next steps
Use the agreed format
Keep track of progress
Explain each change briefly
Record the result locally
Do a final review
Read these instructions carefully
Return only the requested content
Obtain explicit permission
Do not take any action
Preserve private information
Apply the chosen settings
Open the source file
Do not modify the source
Select the requested items
Keep the answer short
Use the input as provided""".splitlines()

DEV_BOILER="""Zeige die fertige Fassung
Prüfe die vorliegenden Informationen
Kennzeichne mögliche Probleme
Gib die Auswertung als Tabelle aus
Bitte den Nutzer bei Unklarheiten um Hilfe
Wähle die vorhandene Eingabedatei
Sichere die Änderungen separat
Gib das Resultat direkt im Chat aus
Do not publish anything
Explain the steps you took
List any missing fields
Use only approved content
Present the result as a short list
Keep a copy of the input
Inspect the provided attachment
Always confirm the destination first""".splitlines()

def topics(development):
    groups=[]
    for row in (DEV if development else TRAIN):
        fields=row.split('|')
        assert len(fields)==8,row
        groups.append((fields[:4],fields[4:]))
    if not development:
        from contrast import tasks
        for de,en in zip(tasks[:40],tasks[40:],strict=True):
            groups.append((de.split('|'),en.split('|')))
        # Extract the original training topics from labels, never from test-generation code.
        training={};topics_all=set()
        for r in rows(D/'train.jsonl'):
            topics_all.add(r['purpose'])
            for h in r['findings']:
                if h['label']==LABELS[5]:
                    s=canonical(r['text'][h['start']:h['end']])
                    training.setdefault(s,set()).add(r['purpose'])
        # Learn which task accepts each repeated instruction using annotated positives.
        true={}
        for r in rows(D/'train.jsonl'):
            actions={canonical(s) for _,_,s in units(r['text'])}
            for s in actions:
                if s in training and r['purpose'] not in training[s]:
                    true.setdefault((r['language'],r['purpose']),set()).add(s)
        # One-language examples appended separately to avoid guessing translation alignment.
        for (lang,p),steps in sorted(true.items()):
            fields=[p]+sorted(steps)
            groups.append((fields,None) if lang=='de' else (None,fields))
    return groups

def canonical(s):
    return re.sub(r'^.{1,25}?\s+—\s+', '',s).strip()

def examples(development):
    rng=random.Random(5997+development)
    groups=topics(development)
    actions=set()
    out=[]
    for i,pair in enumerate(groups):
        for lang,t in enumerate(pair):
            if t is None:continue
            for action in t[1:]:
                actions.add(action)
                out.append((t[0],action,1))
                if pair[1-lang] is not None:
                    out.append((pair[1-lang][0],action,1))
                others=[q[lang][0] for j,q in enumerate(groups) if q[lang] and j!=i]
                foreign=[q[1-lang][0] for j,q in enumerate(groups) if q[1-lang] and j!=i]
                for p in rng.sample(others,5)+rng.sample(foreign,2):
                    out.append((p,action,0))
    background=set(DEV_BOILER if development else BOILER)
    if not development:
        background.update(r['line'] for r in rows('.cache/weak.jsonl'))
        for r in rows(D/'train.jsonl'):
            for _,_,s in units(r['text']):
                v=canonical(s)
                if v not in actions:background.add(v)
    # Alignment labels only apply to topic-specific actions. Other clauses train the gate.
    items=[dict(purpose=p,text=s,kind='related' if val else 'unrelated') for p,s,val in sorted(set(out))]
    items.extend(dict(purpose='',text=s,kind='background') for s in sorted(background-actions))
    return items

if __name__=='__main__':
    for development in (False,True):
        data=examples(development)
        print(Counter(r['kind'] for r in data),len(set(r['text'] for r in data)),flush=True)
        save(D/('alignment-dev.jsonl' if development else 'alignment-train.jsonl'),data)
