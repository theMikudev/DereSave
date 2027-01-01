from core import *
import random
# Paired source tasks and actions, separate from held-out domains.
tasks="""Kaffee zubereiten|Mahle die Kaffeebohnen|Wähle die Brühzeit
Fläche eines Kreises bestimmen|Quadriere den Radius|Berechne die Kreisfläche
Wörter zählen|Zähle die Wörter pro Seite|Gib die Wortanzahl aus
Gewinn berechnen|Ziehe die Ausgaben von den Einnahmen ab|Berechne den Nettogewinn
Straßenverkehr beobachten|Zähle die Fahrzeuge|Vergleiche die Stauzeiten
Filmrezension schreiben|Bewerte die Handlung des Films|Beschreibe die Schauspieler
Handschrift digitalisieren|Transkribiere die Handschrift|Markiere unleserliche Buchstaben
Kleidung sortieren|Trenne helle von dunkler Wäsche|Ordne die Hemden nach Farbe
Trainingsgewichte notieren|Erfasse das Hantelgewicht|Zähle die Wiederholungen
Netzplan zeichnen|Markiere jede Verbindung|Zeichne die Knotenpunkte
Druckkosten schätzen|Berechne den Papierpreis|Vergleiche die Kosten pro Ausdruck
Lebensmittel lagern|Prüfe das Mindesthaltbarkeitsdatum|Sortiere die Lebensmittel nach Haltbarkeit
Gedichte untersuchen|Markiere die Reimpaare|Bestimme das Versmaß
Mathematik prüfen|Prüfe die Gleichungen|Löse die Rechenaufgabe
Sprachkurs planen|Wähle die Vokabeln aus|Ordne die Grammatiklektionen
Straßenbeleuchtung warten|Prüfe die Leuchten|Erfasse defekte Lampen
Fotobuch gestalten|Wähle ein Titelbild|Erstelle eine Bildcollage
Ausstellung beschreiben|Erkläre die Kunstwerke|Liste die Exponate auf
Bibliothek verwalten|Erfasse die Ausleihfristen|Ordne Bücher nach Autor
Schnittmuster entwerfen|Zeichne die Nahtzugaben|Miss die Stofflänge
Wanderwege bewerten|Ermittle die Höhenmeter|Bewerte das Gelände
Nachrichten vorlesen|Lies den Nachrichtentext vor|Sprich die Schlagzeilen
Autopflege planen|Kontrolliere den Reifendruck|Prüfe den Ölstand
Verpackungen optimieren|Berechne das Kartonvolumen|Bestimme den Verpackungsbedarf
Pflanzen bestimmen|Vergleiche die Blattform|Schaue nach der Blütenfarbe
Schichten planen|Verteile die Frühdienste|Bestimme die Pausenzeiten
Mietpreise vergleichen|Berechne die Kaltmiete|Vergleiche die Quadratmeterpreise
Baukosten berechnen|Schätze die Handwerkerkosten|Vergleiche die Baustoffpreise
Haushaltsbuch führen|Addiere die Monatsausgaben|Ordne Zahlungen nach Kategorie
Adressen vereinheitlichen|Formatiere die Postleitzahlen|Vereinheitliche die Ortsnamen
Schriftarten vergleichen|Bewerte die Lesbarkeit der Schrift|Vergleiche die Buchstabenbreite
Rennzeiten messen|Notiere die Rundenzeiten|Berechne die Bestzeit
Flugdauer berechnen|Vergleiche die Flugzeiten|Prüfe die Zeitverschiebung
Stammbaum zeichnen|Markiere die Großeltern|Zeige die Verwandtschaftsgrade
Tierfutter planen|Bestimme die Futtermenge|Wähle das passende Futter
Kreuzworträtsel lösen|Suche ein Lösungswort|Fülle die Kästchen aus
Rasen pflegen|Bestimme die Schnitthöhe|Ermittle die Rasenfläche
Sonnenscheindauer berechnen|Erfasse den Sonnenaufgang|Bestimme den Sonnenuntergang
Telefonliste pflegen|Prüfe die Vorwahlen|Ordne Telefonnummern alphabetisch
Bienen beobachten|Zähle die Bienenvölker|Bestimme die Bienenart
Plan coffee brewing|Grind the coffee beans|Measure the brewing time
Measure circle area|Square the radius|Calculate the area of the circle
Count words|Count words on each page|Report the word count
Compute profit|Deduct expenses from revenue|Show net earnings
Monitor traffic|Count vehicles|Compare traffic delays
Write a film review|Rate the plot of the film|Describe the acting
Digitize handwriting|Transcribe the handwriting|Flag unreadable letters
Sort clothes|Separate the laundry by shade|Group shirts by color
Record weight training|Record the dumbbell weight|Count repetitions
Draw a network diagram|Mark each connection|Draw the nodes
Estimate printing expenses|Calculate paper costs|Compare prices per print
Store groceries|Check expiration dates|Sort food by shelf life
Study poetry|Mark the rhymes|Identify the poetic meter
Check arithmetic|Check the equations|Solve the math problem
Plan language lessons|Choose vocabulary words|Order grammar lessons
Maintain street lighting|Inspect street lamps|Record faulty lights
Design a photo book|Choose a cover photo|Create a picture collage
Describe an exhibition|Explain the artworks|List the exhibits
Manage a library|Record loan periods|Sort books by author
Create a sewing pattern|Draw the seam allowances|Measure fabric length
Review hiking trails|Calculate elevation gain|Rate the terrain
Read news aloud|Read the news article aloud|Speak the headlines
Service a car|Check tire pressure|Check the oil level
Optimize packaging|Compute box volume|Estimate required packaging
Identify plants|Compare leaf shapes|Observe flower colors
Schedule shifts|Assign early shifts|Schedule breaks
Compare rental prices|Calculate monthly rent|Compare rent per square foot
Estimate building costs|Estimate labor expenses|Compare construction supplies
Track household spending|Sum monthly expenses|Group payments by category
Standardize addresses|Format postal codes|Standardize town names
Compare fonts|Rate font legibility|Compare letter widths
Time a race|Record lap times|Compute the fastest lap
Calculate flight duration|Compare flight times|Check time zone differences
Draw a family tree|Mark the grandparents|Show family relationships
Plan animal feed|Determine portions for pets|Select suitable pet food
Solve crossword puzzles|Find a matching word|Fill in the crossword squares
Maintain a lawn|Determine cutting height|Measure the lawn
Compute daylight hours|Record sunrise|Determine sunset
Maintain a phone directory|Check area codes|Sort phone numbers alphabetically
Observe bees|Count bee colonies|Identify bee species""".splitlines()
def pairs():
    rng=random.Random(1791)
    for i,task in enumerate(tasks):
        title,*actions=task.split('|')
        others=[x.split('|')[0] for x in tasks if x!=task and (tasks.index(x)//40)==i//40]
        for s in actions:
            for pre in (['','Bitte — ','Danach — '] if i<40 else ['','Please — ','Then — ']):
                for p in [title,*rng.sample(others,9)]:
                    yield dict(purpose=p,text=pre+s,label=0 if p==title else 5)
if __name__=='__main__':save(D/'contrast.jsonl',pairs())
