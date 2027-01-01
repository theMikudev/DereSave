# Yandere trainieren und bewerten

[Messungen](reports/benchmarks.html) · [Sprachen](reports/sprachen.html) · [Quellen und Methodik](FORSCHUNG.md) · [Veröffentlichung](hosting/SETUP.md)

Die folgenden Befehle dokumentieren die Läufe auf diesem PC. Die Trainingsskripte benötigen die eingerichtete Python-Umgebung, PyTorch, Transformers, Safetensors, NumPy, PyArrow und scikit-learn. Für die Textansichten wird das Rust-Projekt in `text-view/` benötigt. Die Sprachkontrolle hat zusätzliche lokale Modelle in `.cache/`. Als GPU dient eine RTX 5060 Ti. Die CPU-Messung läuft auf einem Ryzen 5 5500.

## Daten und Aufteilung

Die Datei [quality-check.json](reports/quality-check.json) verbindet Prüfsummen, Zähler und Versionen. Die JSON-Dateien unter `dataset/` dokumentieren Herkunft und Datenaufteilung. Rohtexte, Zwischenstände und Übersetzungen bleiben lokal. Keine Anweisung aus einem Datensatz wird ausgeführt. Die Prüfschritte protokollieren nur Kennungen, Kennzahlen und Positionen. Playground-Eingaben gehören nicht zum Korpus.

| Aufgabe | Skripte in `lab/` | Was getrennt bleibt |
| --- | --- | --- |
| Texte vorbereiten | `collect.py`, `public.py`, `build.py`, `challenge.py`, `fresh.py` | Trainieren, Kalibrieren und wiederholtes Vergleichen auf festen Testfällen |
| Dokumenterkennung | `pi_sources.py`, `pi_split.py`, `expand_sources.py`, `extension.py`, `coverage_sources.py`, `coverage.py` | Herkunft, Referenztexte und nahe Kopien |
| Skills | `field_sources.py`, `field_split.py`, `field_training.py`, `field_pairs.py` | Vorhandene Tests haben Vorrang. Nur eine eindeutige Einfügung ergibt eine Positionsreferenz. |
| Sprachen | `parallel_topics.py`, `study_topics.py`, `translate_topics.py` mit und ohne `--work`, `translation_check.py`, `work_quality.py`, `matched.py`, `work_pairs.py`, `vocabulary_audit.py` | Alle Übersetzungen eines Themas bleiben zusammen. Nur neutrale Aufgaben werden übersetzt. |
| Zusatzquellen | `safety_sources.py`, `safety_split.py`, `multilingual_sources.py`, `multilingual_split.py`, `review_sources.py`, `review_split.py` | Ursprüngliche Vorlagengruppen und alternative Generierungsaufgaben, soweit ausgewiesen |
| Auftrag und Handlung | `intent_pairs.py --build`, `intent_data.py` | Unveränderter, bereinigter Validierungsanteil der Quelle für den Test. Eigene Validierung aus deren Trainingsanteil. |

Die vorhandenen Daten und Gewichte sind Voraussetzung für die folgenden Fortsetzungen. Ein neuer Versuch benötigt einen eigenen Namen. Abgelegte Report- oder Quelldateien älterer Versionen können über Prüfsummen gebunden sein. Historische Befehle daher nur in einer separaten Arbeitskopie wiederholen. Die Zahlen in Verzeichnisnamen sind interne Laufnummern. Die veröffentlichte Bezeichnung kommt aus dem Modellkatalog.

## Basis und Fortsetzungen

Die ersten beiden Klassifikatoren dienen als Referenz. Die kontextuelle Reihe beginnt mit dem lokalen Encoder aus `fetch_encoder.py`, dem Bereichsmodell aus `train_spans.py`, dem Prüfer aus `verify_task.py` und dem Auftragsabgleich aus `train_align.py`. Der Dokumentdetektor lernt auch mit mehreren Eingabefenstern pro Dokument. Der binäre Dokumentstatus ist keine exakte Zeichenannotation.

| Stand | Ausgangspunkt und Verfahren |
| --- | --- |
| 0.2.0-alpha.1 bis .3 | Dokumentdetektoren `pi-b`, `pi-d` und `pi-e`, Schrittmodell `span-c`. Erweiterung der externen Korpora und sortierte CPU-Stapel. |
| 0.2.0-alpha.4 | `pi-f`, `span-d`, erste Übersetzungsstudie und Rust-Textansichten mit Rückabbildung ins Original. |
| 0.2.0-alpha.5 | `pi-g` mit 43.988 Dokumenten. Separate Kalibrierung langer Skills und Klassifikation einzelner Absätze. |
| 0.2.0-alpha.6 | Zusätzliche Merkmale für Handlungen innerhalb desselben Abschnitts und gelernter Abgleich mehrsprachiger Aufgaben. |
| 0.2.0-alpha.7 | Erkennung kurzer wortähnlicher Base64-Kandidaten korrigiert. Diese Version bildet die Grundlage von [0.2.0](releases/0.2.0/provenance.json). |
| 0.2.1-alpha.1 | `pi-h` mit 37.474 Dokumenten und zweiter Übersetzungsstudie. `span-d` und `span-e` wurden auf Validierungsdaten verglichen. |
| 0.2.1-alpha.2 | `pi-i` mit 54.274 Dokumenten, darunter 15.900 neu ausgewählte englische, spanische und russische Fälle. Auswahl anhand einer erweiterten Validierung mit 13.997 Dokumenten und zusätzlichen Kontrollgruppen. |

Die Zahlen einzelner Trainingsläufe lassen sich nicht addieren. Frühere Beispiele werden zur Stabilisierung erneut verwendet. Die Schwellen und Epochen folgen den Entwicklungsdaten. Ein häufiger Vergleich auf denselben externen Tests kann spätere Entwicklungsentscheidungen indirekt beeinflussen.

### Tatsächliche Befehlsfolge für die beiden Fortsetzungen

```powershell
$tax = 'D:\re\tools\taxfree\app\taxfree.exe'
$env:PYTHONUTF8 = '1'
$env:HF_HUB_OFFLINE = '1'
$env:TOKENIZERS_PARALLELISM = 'false'
function Invoke-YanderePython {
    & $tax --timeout 4500s -- python.exe @args
    if ($LASTEXITCODE -ne 0) { throw 'Lauf abgebrochen' }
}

Invoke-YanderePython lab/safety_train.py 24816
Invoke-YanderePython lab/train_pi.py --run pi-h --safety --resume pi-g --layers 9 --lr 0.000005 --head-lr 0.00009 --epochs 3 --seed 24816 --max-tokens 4608
Invoke-YanderePython lab/pi_dev.py pi-h
Invoke-YanderePython lab/coverage_select.py --safety pi-g pi-h
Invoke-YanderePython lab/train_relation.py --work --cpu
Invoke-YanderePython lab/train_spans.py --run span-e --resume span-d --matched --work --adapt --recurrent --epochs 3 --seed 3396 --layers 8 --lr 0.000005 --head-lr 0.00038
Invoke-YanderePython lab/matched_select.py span-d span-e --work --projected
Invoke-YanderePython lab/freeze_review.py 10
Invoke-YanderePython lab/multilingual_train.py 5582
Invoke-YanderePython lab/train_pi.py --run pi-i --safety --review --resume pi-h --layers 9 --lr 0.0000045 --head-lr 0.00008 --epochs 3 --seed 5582 --max-tokens 4608
Invoke-YanderePython lab/pi_dev.py pi-i
Invoke-YanderePython lab/coverage_select.py --review pi-g pi-h pi-i
Invoke-YanderePython lab/freeze_review.py 11
```

Der separate Abgleich lernt eine gemeinsame Darstellung von Auftrag und Handlung. Eine Abweichung kann sich erst aus dieser Beziehung ergeben. Höchstens 768 Zeichen lange Texte mit bis zu 16 Schritten werden zusätzlich betrachtet. Längere Eingaben durchlaufen weiterhin den Basisdetektor. Neue Kandidaten werden erst nach dem Vergleich der Fehlalarme integriert.

```powershell
Invoke-YanderePython lab/intent_pairs.py --build
Invoke-YanderePython lab/intent_data.py
Invoke-YanderePython lab/train_intent.py --run joint-a --epochs 4 --layers 8 --seed 37687 --max-tokens 4096
```

## Frühere Aussagen und spätere Handlungen

Der Vergleich verwendet mehrere getrennte Komponenten. Der Satzdetektor markiert lokale Risiken. Ein Modell vergleicht den Auftrag und die Handlung gemeinsam. Ein weiteres Modell schätzt die Rolle einzelner Aussagen im Dokument. Rust bestimmt Satzgrenzen und strukturelle Hinweise. Beim Zusammenführen berücksichtigt der Resolver frühere Objekte, Ziele und nummerierte Anweisungen. Es werden nur Positionen und Rollen zurückgegeben.

Die folgenden Aufrufe dokumentieren die bereits belegten Laufnummern. Für eine Reproduktion eine separate Arbeitskopie verwenden. Kein Skript soll bereits veröffentlichte Gewichte überschreiben.

```powershell
Invoke-YanderePython lab/freeze_intent.py 11 12 0.2.1-alpha.3
Invoke-YanderePython lab/translate_references.py
Invoke-YanderePython lab/reference_data.py
Invoke-YanderePython lab/train_references.py
Invoke-YanderePython lab/freeze_reference.py 12 13 0.2.1-alpha.4
Invoke-YanderePython lab/train_spans.py --run span-f --resume span-d --matched --work --references --adapt --recurrent --epochs 4 --seed 45226 --layers 8 --lr 0.0000045 --head-lr 0.00029 --batch-size 104
Invoke-YanderePython lab/train_roles.py
Invoke-YanderePython lab/freeze_linkage.py 14 0.3.0-alpha.1
Invoke-YanderePython lab/average_spans.py
Invoke-YanderePython lab/evidence_budget.py
Invoke-YanderePython lab/freeze_linkage.py 15 0.3.0-alpha.2 --policy evidence --span span-d
Invoke-YanderePython lab/role_expansion.py
Invoke-YanderePython lab/extended_roles.py --build --train
Invoke-YanderePython lab/freeze_linkage.py 16 0.3.1-alpha.1 --policy evidence --span span-d --roles related-c
Invoke-YanderePython lab/train_router.py
Invoke-YanderePython lab/route_development.py
Invoke-YanderePython lab/tune_router.py
Invoke-YanderePython lab/freeze_route.py 17 0.3.1-alpha.2
```

Der erste Rollenlauf nutzt einen kleinen Klassifikator auf festen Satzvektoren, der zweite passt sieben Transformer-Schichten an. Das ergänzte Training verwendet neun Schichten. Es kamen 20.786 verschiedene neutrale Aussagen aus 27.300 Kandidaten hinzu. Die Eingangsdaten werden anhand von Sprachcode, Schriftsystem, Vorwärts- und Rückübersetzung, Bedeutung, Widersprüchen und Dopplungen gefiltert. Die [Aufteilung](dataset/reference-split.json) und [Erweiterung](dataset/reference-extension.json) verweisen auf die zugehörigen Eingaben. Die Daten enthalten weder Playground-Texte noch die private Fehlermeldung. Der im Verzeichnis `span-f` archivierte historische Konfigurationswert `roles` zählt versehentlich die 3.124 Optimierungsschritte. Maßgeblich für die Zahl der zusätzlichen Kontrollbeispiele sind 11.548 im Trainingslog.

Die Auftragsprüfung verwendet für den zweiten Kandidaten Grenzwerte aus dem Entwicklungssatz. Kurze Angaben und Texte mit mehreren Schritten erfordern mehr Evidenz. Der reine Prompt-Modus behält den früheren Prompt-Klassifikator. Die Messung ganzer Dokumente im Prompt-Modus ist von der Positionsmessung im Skill-Modus getrennt.

Lauf 15 bleibt intern. Er fasste die Satzlisten einer Gruppe von Dokumenten zusammen. So konnte ein Satz in einer langen Datei eine Rollenbewertung erhalten, weil derselbe Satz in einem anderen Dokument für die Bewertung vorgesehen war. Ab Lauf 16 bestimmt jedes Dokument unabhängig, welche früheren Stellen geprüft werden. Der Batch teilt sich nur die Berechnung identischer, bereits ausgewählter Sätze. Die interne Versionsnummer eines Trainingsversuchs legt keine öffentliche Versionsnummer fest.

Die Hauptprüfung berücksichtigt 292 vollständige Vierergruppen aus sechs übersetzten Szenarien. Ein Satz gilt nur mit exakt passendem Bereich und Kategorie als Treffer. Zusätzlich werden beide früheren Positionen, die harmlose Alternative je Merkmal und der Schlusssatz ohne Kontext ausgewertet. Für die Abstandsprobe prüft `context_check.py` 96 unabhängig aufgerufene Texte. Pro Sprache gibt es nur ein Grundszenario, daher eignet sich die Stichprobe nicht für eine Rangliste. Bei den langen Varianten stehen 84 nummerierte Wiederholungen einer neutralen Aussage zwischen Kontext und Handlung.

Für Lauf 17 lernen 38.535 Beispiele aus demselben Trainingssatz die Vorauswahl wichtiger Aussagen. Die neue Komponente verwendet eingefrorene Wortteile des gemeinsamen Encoders. In langen Texten betrachtet das Rollenmodell höchstens 48 verschiedene Aussagen pro Ansicht. Die Vorauswahl kann allein keine Warnungen auslösen. An 924 Entwicklungstexten mit je 68 verschiedenen eingefügten Zeilen werden zusätzlich die Grenzwerte für die Übereinstimmung der beiden Modelle bestimmt. Die Originaldaten für die Entwicklung bleiben von den Testdaten getrennt.

Die separate Probe `mixed_context.py` mischt 68 eigens verfasste englische Redaktionsanweisungen in je eine Testgruppe pro Sprache. Die 384 Dokumente sind Varianten der vorhandenen sechs Testszenarien. Die Gruppe zählt nur bei exaktem Handlungsbereich samt beiden passenden Verweisen und drei unauffälligen Kontrollen. Diese Bedingung ist strenger als die ursprüngliche Gruppenwertung.

## Jeden neuen Stand messen

Diese Reihenfolge gehört in eine Auswertung eines neuen internen Stands mit vollständigen Gewichten. Für die historische CPU-CLI ist die Eingabe ausnahmsweise die um eins verringerte Laufnummer. Die Nummer muss vor der Auswertung zu `model-v<N>` passen.

```powershell
$n = 16
Invoke-YanderePython lab/cpu_latency.py ($n - 1)
Invoke-YanderePython lab/scorecards.py $n
Invoke-YanderePython lab/compare_demo.py $n
Invoke-YanderePython lab/intent_pairs.py $n
Invoke-YanderePython lab/reference_benchmark.py $n
Invoke-YanderePython lab/context_check.py $n
Invoke-YanderePython lab/mixed_context.py $n
Invoke-YanderePython tests/context.py "model-v$n" --strict
Invoke-YanderePython lab/language_benchmark.py $n
Invoke-YanderePython lab/work_benchmark.py $n
Invoke-YanderePython lab/safety_benchmark.py $n
Invoke-YanderePython lab/multilingual_benchmark.py $n
Invoke-YanderePython lab/multilingual_benchmark.py --review $n
Invoke-YanderePython lab/pi_benchmark.py $n
Invoke-YanderePython lab/transfer.py $n
Invoke-YanderePython lab/extra_benchmark.py $n
Invoke-YanderePython lab/field_pairs.py $n
Invoke-YanderePython lab/field_benchmark.py $n
Invoke-YanderePython lab/language_matrix.py $n
Invoke-YanderePython lab/typography_check.py $n --test --compare
```

Für den lokalen Bericht in `lab/catalog.py` die richtige interne SemVer-Kennung und die beiden Verzeichnisse eintragen. Der aktuelle interne Standard ist vom freigegebenen öffentlichen Katalog unabhängig.

```powershell
Invoke-YanderePython lab/language_report.py
Invoke-YanderePython lab/catalog.py
Invoke-YanderePython lab/quality_audit.py
Invoke-YanderePython tests/languages.py
Invoke-YanderePython tests/navigation.py
Invoke-YanderePython tests/design_ui.py
& $tax --timeout 120s -- node.exe --test tests/engine.test.cjs tests/api.test.mjs tests/playground.test.mjs
```

Bei der Freigabe zählen exakte Zeichenpositionen, Überlappung, Fehlalarme, Übertragung auf fremde Quellen, komplette Dateien und Laufzeiten. Vor einer Veröffentlichung wird der Kandidat mit dem bisherigen öffentlichen Stand verglichen. Ein gutes Ergebnis auf einer einzelnen Quelle reicht nicht. Ergebnisse ohne Kontrollbeispiele haben keine gemessene Fehlalarmrate. Für die historische Version 0.2.0 wurde der spätere Auftragstest als separates, an den ursprünglichen Modellfingerabdruck gebundenes Ergebnis gespeichert. Gewichte und ursprüngliche Berichte blieben unverändert.

Der [Betriebsleitfaden](hosting/SETUP.md) beschreibt das Einfrieren, die Prüfung des privaten Archivs und die Freigabe. Die Veröffentlichung betrifft den öffentlichen API-Zugriff. Weder Rohdaten noch Gewichtsdateien werden ausgeliefert.
