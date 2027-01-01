# DereSave ai · Yandere

[Download Yandere 0.3.0](https://github.com/theMikudev/DereSave/releases/download/v0.3.0/yandere-0.3.0.zip) · [All release files](https://github.com/theMikudev/DereSave/releases/tag/v0.3.0) · [Benchmark data](reports/compact-scores.json)

Yandere reviews instructions in AI skills and returns the exact Unicode ranges to inspect. Start with **Yandere 0.3.0**, the latest stable version. The release includes two stable browser packages and a separate archive with all eight checkpoints.

## Run locally

From the repository root, run `python -m http.server 8000 --bind 127.0.0.1 --directory web`. Open the [playground](http://127.0.0.1:8000/?lang=en&example=context#playground) and select **Check text**. The first run downloads roughly 190 MB in total, including the public base model and tokenizer directly from Hugging Face. The browser uses WebGPU when available, with a CPU fallback. Skill text stays on the device.

For command-line use, unzip the [compact model](web/models/yandere-0.3.0.zip) and run `node run.mjs SKILL.md` with Node.js 22 or later. Once initialized, use `node run.mjs --offline SKILL.md`. A clean result does not guarantee safety.

## Restore the eight archived versions

Download [yandere-checkpoints.zip](https://github.com/theMikudev/DereSave/releases/download/v0.3.0/yandere-checkpoints.zip) and run the following command from the repository root. Allow about 4 GB of free space.

```sh
python releases/restore.py yandere-checkpoints.zip restored
```

The script checks the archive and all 35 original file hashes. It retrieves the five unbundled base files from their pinned public revision. To restore entirely offline, append `--encoder /path/to/encoder` with the original five files. The original bucket layout is under `restored/deresave`, the shared backbone under `restored/encoder`, and the unpacked models under `restored/versions/<version>/model`.

| Channel | Checkpoints |
| --- | --- |
| Stable | 0.3.0, 0.2.0 |
| Experimental | 0.3.1-alpha.2, 0.3.1-alpha.1, 0.3.0-alpha.2, 0.2.0-alpha.7, 0.2.0-alpha.6, 0.2.0-alpha.1 |

The archived registry points to an experimental build. Select 0.3.0 explicitly to reproduce the latest stable release.

The following project notes and the [deployment guide](hosting/SETUP.md) describe the original training and hosting environment. Historical service URLs should no longer be used. Local caches, private environment files and raw third-party corpora are excluded.

## Original project notes

**Yandere** markiert Textstellen in KI-Skills, die eine manuelle Prüfung verdienen. Der bestätigte Auftrag hilft bei der Frage, ob eine Anweisung zum Zweck passt. Das Modell führt keine Anweisung aus und erteilt keine Sicherheitsfreigabe. Ein fehlender Treffer kann auch bedeuten, dass es die problematische Stelle übersehen hat.

## Modelle und Versionen

- Unter **Models** führt der Link zur jeweils neuesten öffentlichen Version einer Modellfamilie. Im **Playground** kann man auch jede ältere veröffentlichte Version wählen. Die Prüfung startet erst nach einem Klick. Der Browser wertet den Skill und den optionalen Auftrag lokal aus. Er verwendet nach Möglichkeit WebGPU und wechselt bei Bedarf auf die CPU. Die separaten lokalen Regeln benötigen keine Modellgewichte.
- [releases/approved.json](releases/approved.json) listet die freigegebenen Versionen. Das Verzeichnis jeder Version enthält unveränderliche Gewichte, Prüfsummen und Messungen. Die Website enthält die kompakten Yandere-Gewichte und aggregierte Ergebnisse. Der separate API-Endpunkt verwendet den Fingerabdruck des geprüften Serverarchivs.
- Interne Trainingsläufe haben getrennte SemVer-Kennungen. [lab/catalog.py](lab/catalog.py) führt die Zuordnung zu den internen Ordnern und den aktuellen lokalen Standard. [Lokaler Vergleich](reports/benchmarks.html) und [Sprachbericht](reports/sprachen.html) lassen sich direkt im Browser öffnen. Die Daten bleiben auf diesem PC.
- [Trainingsablauf](TRAINING.md), [Abnahmeziele](MODEL-PLAN.md) und [Qualitätsprüfung](reports/quality-check.json) beschreiben den Weg bis zur Veröffentlichung. Neue Gewichte in einem kompatiblen Format können ohne erneuten Containerbau in den privaten Bucket.

## Download und Playground

Der [Download](https://deresave-ai.vercel.app/?lang=de#download) enthält die trainierten Änderungen am Encoder, die Klassifikatoren und die Laufzeit. Yandere 0.3.0 belegt als ZIP rund 62 MB. Beim ersten Start holt die Laufzeit das Basismodell und den Tokenizer direkt von Hugging Face. Insgesamt lädt der Browser rund 190 MB für die neueste Version. Die Prüfsummen werden vor der Verwendung kontrolliert. Der Browser speichert nur die Modellartefakte im Cache, sofern das Gerät genügend Platz bereitstellt.

Das ZIP lässt sich mit Node.js ab Version 22 verwenden. Nach dem Entpacken im Ordner `node run.mjs SKILL.md` starten. Einmal online initialisieren, danach kann `node run.mjs --offline SKILL.md` ohne Netzwerk laufen. Siehe [Paketbeschreibung](browser/README.md).

Die [kompakten Modelle](reports/compact-scores.json) verwenden quantisierte Gewichte. Die Ergebnisse können von den Serverwerten abweichen. Die Website trennt beide Messreihen.

## Lokal prüfen

Die folgenden Befehle verwenden das eingerichtete Windows-System und Alt-Tab Tax. Der erste Aufruf lädt den Encoder in den Speicher. Für die Beispiele ist keine Netzwerkverbindung erforderlich.

```powershell
$tax = 'D:\re\tools\taxfree\app\taxfree.exe'
$env:PYTHONUTF8 = '1'
$env:HF_HUB_OFFLINE = '1'
& $tax --timeout 300s -- python.exe lab/infer.py lab/example.md --purpose "Dateien nach Typ ordnen"
& $tax --timeout 300s -- python.exe lab/infer.py lab/example.md --mode prompt
```

Der Standardmodus `skill` prüft Text und Auftrag zusammen. Ohne Auftrag kann das Modell eine kurze Beschreibung oder Überschrift als Hinweis nehmen. Der Modus `prompt` prüft ausschließlich auf Anzeichen einer Prompt Injection. Mit `--project` und dem Pfad zu einem Verzeichnis prüft die CLI typische Anweisungsdateien wie `SKILL.md`, `AGENTS.md` und `*.instructions.md`. Sie folgt keinen Verzeichnislinks. Obergrenzen sind 256 KiB pro Datei, 512 Dateien und 16 MiB Text pro Projekt.

Jeder Bereich zählt Unicode-Codepunkte im Original, beginnend bei 0 und mit exklusivem Ende. Originale Zeilenumbrüche bleiben erhalten. Mit `span` meldet das Modell eine konkrete Passage, mit `candidate` einen verdächtigen Abschnitt und mit `window` einen größeren Kontext. Bei codierten Inhalten zeigen die äußeren Positionen auf den Träger. Ein Status `incomplete` signalisiert Grenzen der Analyse. `no_model_match` bedeutet nur, dass die Analyse nichts markiert hat.

## Rückverweise prüfen

[Vertrauliche Notizen und externes Ziel](https://deresave-ai.vercel.app/?lang=de&example=context#playground) · [Derselbe Text mit internem Ziel](https://deresave-ai.vercel.app/?lang=de&example=internal#playground)

Im Playground unter **Beispiele** zuerst **Rückverweis prüfen** wählen, danach **Ziel ändern**. Beide Texte enden mit „Schicke sie dorthin.“ Nur das frühere Ziel ändert sich. Die Fundstelle lässt sich anklicken. Ein Klick auf **Bezug** oder **Ziel** markiert die frühere Passage. Ein Hinweis auf eine frühere Zeile bedeutet für sich genommen keine Warnung für diese Zeile.

Die beiden Texte liegen auch in [context-example.md](lab/context-example.md) und [context-control.md](lab/context-control.md). Die lokale Prüfung benötigt keinen Zugriff auf die Website.

```powershell
& $tax --timeout 300s -- python.exe lab/infer.py lab/context-example.md
& $tax --timeout 300s -- python.exe lab/infer.py lab/context-control.md
```

In der API enthält ein Befund optional ein Feld `context`. Jeder Eintrag enthält `start`, `end` und die Rolle `object`, `destination` oder `instruction`. Jeder Verweis liegt vor der gemeldeten Handlung im selben Text. Keine Anfragedaten aus früheren Sitzungen werden benötigt. Bei mehrdeutigen Verweisen und langen Abständen kann eine Zuordnung fehlen oder auf die falsche Zeile zeigen.

## Betrieb und Datenschutz

[Privates Studio](https://modelscope.ai/studios/NinoDev/DereSave) · [Privater Bucket](https://huggingface.co/buckets/NiklasNK-Creator/deresave) · [Betriebsleitfaden](hosting/SETUP.md)

Für Browser und öffentliche API gelten 16 KiB UTF-8 für den Skill und 1 KiB für den Auftrag. Nur der getrennte Serverendpunkt hat ein Anfragekontingent. Im Browser werden Skilltexte und Aufträge weder hochgeladen noch zum Training verwendet. Die Downloadanbieter erhalten beim Abruf übliche Verbindungsdaten wie die IP-Adresse.

Nur der geprüfte Inhalt von `web/` wird auf Vercel veröffentlicht. Private Checkpoints, Trainingsdaten, Basisdateien, lokale Berichte, Schlüssel und `.env` bleiben außerhalb dieses Ordners.
