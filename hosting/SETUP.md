# DereSave ai · Archived deployment notes

The original Vercel project and private bucket are retired. These instructions describe the previous deployment. For local use and the GitHub checkpoint archive, follow the [current README](../README.md). The original Studio configuration requires a model source before it can reload weights.

[Website](https://deresave-ai.vercel.app/?lang=de) · [Studio](https://modelscope.ai/studios/NinoDev/DereSave) · [Hugging-Face-Bucket](https://huggingface.co/buckets/NiklasNK-Creator/deresave) · [Lokale Messergebnisse](../reports/benchmarks.html)

## Einen Skill prüfen

Im Projektordner `D:\NextGen` mit dem eingerichteten Windows-Benutzer in PowerShell arbeiten. Beim ersten Befehl wird nur der Status abgefragt. Der zweite überträgt die ausgewählte Datei und den angegebenen Auftrag über Vercel zum privaten CPU-Studio.

```powershell
$tax = 'D:\re\tools\taxfree\app\taxfree.exe'
& $tax --timeout 180s -- powershell.exe -NoProfile -File hosting/client.ps1
& $tax --timeout 420s -- powershell.exe -NoProfile -File hosting/client.ps1 -File lab/example.md -Purpose 'Dateien ordnen' -Attempts 12
```

Der Client erwartet eine Unicode-Textdatei bis 64 KiB, auch nach Umwandlung in UTF-8. UTF-16 und UTF-32 brauchen eine Byte-Order-Mark. Die Datei bleibt unverändert. Eingaben an die private API werden von Vercel und ModelScope verarbeitet. Der Anwendungsserver führt den Text nicht aus, schreibt ihn nicht in Anwendungslogs und gibt keine decodierten Inhalte zurück. Die Protokollierung der Plattformanbieter ist davon getrennt.

Für vertrauliche Texte kann dieselbe Prüfung lokal mit der vorhandenen Python-Umgebung, den Gewichten und der Rust-Komponente laufen. Das lokale Limit beträgt 256 KiB pro Dokument.

```powershell
& $tax --timeout 300s -- python.exe lab/infer.py lab/example.md --purpose 'Dateien ordnen'
& $tax --timeout 300s -- python.exe lab/infer.py lab/example.md --mode prompt
```

Für ein lokales Projekt funktioniert `python.exe lab/infer.py <Verzeichnis> --project`. Die CLI liest typische Anweisungsdateien, folgt keinen Links und begrenzt die Prüfung auf 512 Dokumente und insgesamt 16 MiB. `--mode prompt` verwendet den Dokumentdetektor. Der normale Skill-Modus kombiniert ihn mit der Bereichserkennung und dem Abgleich zum Auftrag. Im [Playground](https://deresave-ai.vercel.app/?lang=de#playground) verarbeitet ein lokaler Worker die Eingabe auf der GPU oder der CPU. Erst nach Klick auf „Text prüfen“ lädt er die freigegebenen Modellartefakte, prüft die Hashes und erhält anschließend den Text. Der Browser holt das Basismodell und den Tokenizer direkt von Hugging Face. Die lokale Regeldemo läuft ohne Modelldownload.

## Welche Zugangsdaten wohin gehören

| Ort | Name | Aufgabe |
| --- | --- | --- |
| Studio, Variable | `HF_BUCKET_ID` | `NiklasNK-Creator/deresave` |
| Studio, Secret | `HF_TOKEN` | Lesen des privaten Buckets |
| Studio und Vercel Production, Secret | `STUDIO_API_KEY` | Gemeinsames Dienstgeheimnis |
| Vercel Production | `STUDIO_URL` | `https://studio-ninodev-deresave.api-inference.modelscope.ai` |
| Vercel Production, Secret | `MODELSCOPE_READ_TOKEN` | Lesender Zugriff auf das private Studio |
| Vercel Production, Secret | `DERE_CLIENT_KEY` | Separater Zugang zur privaten Vercel-API |
| Lokal, ignorierte `.env` | `MODELSCOPE_TOKEN` | Explizite Git-Updates und Studioverwaltung |
| Lokal, ignorierte `.env` | `MODELSCOPE_READ_TOKEN` | Direkter Funktionstest |
| Lokal, ignorierte `.env` | `HF_UPLOAD_TOKEN` | Veröffentlichen in den privaten Bucket |

Die beiden Dienstschlüssel liegen lokal im Benutzerprofil unter `%LOCALAPPDATA%\DereSave` und sind mit Windows DPAPI geschützt. `MODELSCOPE_ADMIN_TOKEN` wird für die Inferenz nicht gebraucht. Die Protokolle enthalten keine vorgesehenen Tokenwerte. Geheimnisse gehören weder in URLs noch in Git, in einen Client-Build oder in den Chat. Falls ein abgebildeter Zugangsschlüssel echt war, beim Anbieter widerrufen und ersetzen.

## Neue Version von Yandere

Das Modell hat eine eigene SemVer-Kennung. Jede Kennung ist unveränderlich. Für ein neues Modellverzeichnis die Variable entsprechend setzen. Der folgende Ablauf verwendet das in der lokalen Modellliste ausgewählte Modell.

```powershell
& $tax --timeout 180s -- python.exe hosting/publish.py
& $tax --timeout 900s -- python.exe hosting/publish.py --archive-only --upload
```

Der erste Aufruf kontrolliert die Dateien lokal. Der zweite lädt geänderte Objekte in den privaten Bucket, ohne das laufende Modell umzuschalten. Die ausgegebene Versionsnummer in `$version` übernehmen. Der folgende Befehl ermittelt dafür den lokalen Standard.

```powershell
$version = (& $tax --timeout 30s -- python.exe -c "import sys; sys.path.insert(0,'lab'); from catalog import CURRENT; print(CURRENT)" | Out-String).Trim()
& $tax --timeout 900s -- python.exe hosting/verify_bucket.py --version $version
if ($LASTEXITCODE -ne 0) { throw 'Bucket check failed' }
& $tax --timeout 180s -- python.exe hosting/publish.py --activate $version --upload
if ($LASTEXITCODE -ne 0) { throw 'Activation failed' }
& $tax --timeout 180s -- powershell.exe -NoProfile -File hosting/client.ps1 -Refresh
& $tax --timeout 420s -- powershell.exe -NoProfile -File hosting/client.ps1 -Attempts 12
```

`checking` bestätigt den Start der Prüfung. Maßgeblich sind `status=ready`, die aktive `version` und ein echter Scan. Bei einer Aktualisierung kann das bisherige Modell noch für kurze Zeit antworten. Mit `--activate 0.2.0-alpha.1 --upload` lässt sich die frühere Version wieder auswählen. Den Refresh anschließend erneut ausführen. Für dieses Verfahren ist kein Studio-Upload erforderlich. Künftige Modelle mit neuen Laufzeitfunktionen brauchen zuerst eine kompatible Laufzeit.

## Ein öffentliches Modell freigeben

Eine interne Version bleibt privat, auch wenn sie im Bucket aktiv ist. Öffentliche Versionen sind feste, einzeln überprüfte Archive. Öffentliche Nutzer bekommen ausschließlich die Analyseergebnisse. Der freigegebene Stand ist über den Fingerabdruck der vollständigen Dateiliste an die gespeicherten Gewichte gebunden.

Vorbereitung im Projektordner mit den gewählten Kandidaten- und Release-Nummern. Die Werte im Beispiel nur für eine neue Freigabe mit diesen Nummern verwenden. Bestehende Ordner werden nie überschrieben.

```powershell
$sourceVersion = '0.3.1-alpha.1'
$release = '0.3.0'
& $tax --timeout 1200s -- python.exe lab/quality_audit.py
if ($LASTEXITCODE -ne 0) { throw 'Benchmark audit failed' }
& $tax --timeout 1200s -- python.exe lab/prepare_release.py $release --candidate $sourceVersion
if ($LASTEXITCODE -ne 0) { throw 'Freeze failed' }
& $tax --timeout 900s -- python.exe tests/release_model.py $release
if ($LASTEXITCODE -ne 0) { throw 'Frozen model differs from its candidate' }
& $tax --timeout 900s -- python.exe hosting/publish.py --folder "releases/$release/model" --archive-only --upload
if ($LASTEXITCODE -ne 0) { throw 'Archive failed' }
& $tax --timeout 900s -- python.exe hosting/verify_bucket.py --version $release
if ($LASTEXITCODE -ne 0) { throw 'Verification failed' }
& $tax --timeout 180s -- python.exe lab/prepare_release.py $release --approve
if ($LASTEXITCODE -ne 0) { throw 'Catalogue update failed' }
& $tax --timeout 1200s -- python.exe lab/quality_audit.py
& $tax --timeout 180s -- node.exe --test tests/engine.test.cjs tests/api.test.mjs tests/playground.test.mjs
& $tax --timeout 300s -- python.exe tests/navigation.py
```

Der lokale Freigabeschritt prüft die Quittung der Bucket-Verifikation, die Modellkennung, die eingefrorenen Messwerte und die Dateihashes. `releases/approved.json` ist die gemeinsame Freigabeliste für `web/releases.js` und `web/lib/released.mjs`. Vor der Veröffentlichung neue und frühere Ergebnisse vergleichen. Insbesondere prüfen, ob der Gewinn bei der Erkennung durch mehr Fehlalarme erkauft wurde und ob vollständige Skills gut genug funktionieren. Erst nach bestandenen Prüfungen ausschließlich `web/` im bestehenden Vercel-Projekt veröffentlichen. Nur die kompakten freigegebenen Yandere-Gewichte kommen mit der Website auf Vercel. Die Basisdateien, privaten Gewichte, Prüfdaten, lokalen Berichte, Schlüssel und Rohtexte bleiben außerhalb von Vercel.

### Browserpakete

Der Exporter liest die Freigabeliste und prüft vor jeder Umwandlung die Dateien anhand des eingefrorenen Manifests. Die Routine gilt für das aktuelle Modellformat. Weitere Architekturen benötigen einen passenden Exporter. Der Rust-Build braucht das Target `wasm32-unknown-unknown`. Das unveränderte Basismodell aus der in `web/downloads.js` festgelegten Quelle muss für den lokalen Benchmark unter `.cache/base.onnx` vorliegen. Der Test prüft die SHA-256-Summe vor der Auswertung.

```powershell
& $tax --timeout 300s -- python.exe browser/build.py
& $tax --timeout 300s -- python.exe tests/browser_local.py --only-downloads
foreach ($version in (Get-Content -Raw -LiteralPath 'releases/approved.json' | ConvertFrom-Json)) {
    & $tax --timeout 600s -- node.exe tests/compact_benchmark.mjs $version
}
& $tax --timeout 120s -- python.exe tests/compact_metrics.py
& $tax --timeout 180s -- python.exe browser/build.py --package-only
& $tax --timeout 180s -- python.exe browser/verify.py
& $tax --timeout 480s -- python.exe tests/browser_local.py
& $tax --timeout 480s -- python.exe tests/browser_local.py --cpu --no-downloads
```

Der zweite Paketlauf übernimmt ausschließlich Messwerte zum passenden ZIP-Hash und Testsatz. `browser/verify.py` kontrolliert die erlaubten Dateien und Größen, den Ursprung jeder Version, die enthaltenen Komponenten und ihre Prüfsummen. Das bestehende Vercel-Projekt verwendet nur `web/` als Deployment-Ordner. Große ZIP-Dateien über die Vercel CLI im verknüpften Ordner veröffentlichen. Nach dem Deployment `tests/browser_local.py --live` ausführen und die heruntergeladenen Pakete prüfen.

Die Modellseite wählt die höchste stabile SemVer je Modell. Im Playground bleiben auch alle früher freigegebenen Versionen wählbar. Ein Wechsel des privaten Standardmodells ändert keine dieser Versionen. Bei einem Rückruf die betroffene Version aus `releases/approved.json` entfernen, den Katalog erneut erstellen, die Tests ausführen und die Website erneut bereitstellen. Alte Archive anschließend für die Nachvollziehbarkeit unverändert aufbewahren.

```powershell
& $tax --timeout 360s -- python.exe tests/navigation.py --live
& $tax --timeout 420s -- python.exe tests/live_public.py $release
& $tax --timeout 420s -- python.exe tests/live_context.py --contrast
```

Der zweite Test prüft die lokale Modellwahl und die Zeichengrenzen. Der dritte öffnet zwei neutrale Beispiele und prüft auf einem Mobilformat beide Verweise sowie die Gegenprobe mit einem anderen Ziel. Diese Tests senden keine Skills an die öffentliche API.

Für den privaten Pfad prüft `tests/private_context.ps1 -ExpectedVersion $sourceVersion` zusätzlich, ob die erwartete interne Version wirklich geladen ist. Es prüft die exakte letzte Handlung, die früheren Quellen und ein zulässiges internes Ziel. Ein bereits angenommener Refresh kann noch ein altes Modell bedienen, bis die neue Version vollständig geladen ist.

## Öffentlicher API-Vertrag

Die folgenden Limits gelten für ausdrücklich über die API eingereichte Texte. Der Playground verwendet diesen Pfad nicht.

`POST https://deresave-ai.vercel.app/api/playground` nimmt JSON mit `model`, `version`, `text` und optional `purpose` entgegen. Der Server erlaubt nur genau veröffentlichte Versionen. Ein Wechsel auf den privaten Standard ist ausgeschlossen. Eine Eingabe darf höchstens 16 KiB UTF-8 für den Skill und 1 KiB für den Auftrag belegen. Außerdem gilt das Tokenlimit für Aufträge im Modell. Der private Verwaltungsweg bleibt unter `/api/inference` mit einem getrennten Client-Schlüssel geschützt.

| Ebene | Grenze |
| --- | --- |
| [Vercel Firewall](https://vercel.com/docs/vercel-firewall/vercel-waf/rate-limiting) | 12 Anfragen pro IP in einem festen 60-Sekunden-Fenster auf dem Playground-Pfad |
| Studio je Client | 3 zugelassene Prüfungen in 60 Sekunden und 20 in einer Stunde |
| Studio gesamt | 12 zugelassene Prüfungen in 60 Sekunden und 180 in einer Stunde |
| Gleichzeitige Inferenz | Eine Prüfung für das gesamte Studio |

Vercel bildet aus der [von Vercel gesetzten Adresse](https://vercel.com/docs/headers/request-headers) eine schlüsselgebundene Kennung. IPv6-Adressen desselben /64-Präfixes teilen ein Limit. Bei fehlender gültiger Adresse greift eine gemeinsame Gruppe. Das Studio erhält die Kennung und den Prüftext. Die gleitenden Zeitfenster liegen im Arbeitsspeicher eines Studio-Prozesses. Ein Neustart setzt sie zurück. Bei mehreren Replikaten müssten sie in einen gemeinsamen Datenspeicher umziehen. Die vorgelagerte Vercel-Regel bleibt unabhängig davon aktiv.

HTTP 429 bedeutet Auslastung oder erschöpftes Kontingent. `Retry-After` nennt die Wartezeit. HTTP 503 kann während des Ladens auftreten. Eine erste Anfrage darf bis zu 55 Sekunden auf das passende Archiv warten. Die Website wiederholt Anfragen nicht selbstständig. Der Speicher hält bis zu zwei öffentliche Versionen zusätzlich zum privaten Modell vor. Die Größe des Caches auf der Containerfestplatte wächst mit den verschiedenen geladenen Dateien.

## Ein weiteres Modell hinzufügen

Der Standard für neue Namen ist ein vertrauenswürdiges, in sich geschlossenes ONNX-Textmodell für die CPU. Das Verzeichnis enthält genau die drei Dateien `model.onnx`, `tokenizer.json` und `config.json`. Externe Gewichtsdateien und eigener Modellcode sind nicht vorgesehen. Die Modellversion muss dem Format `1.0.0` oder etwa `0.1.0-alpha.1` entsprechen.

```json
{
  "task": "classification",
  "labels": ["ordinary", "review"],
  "max_length": 512,
  "output": "logits"
}
```

| Aufgabe | Erwartete Ausgabe |
| --- | --- |
| `classification` | Logits mit Form [1, Klassen]. Die API berechnet Softmax. |
| `token-classification` | Logits mit Form [1, Tokens, Klassen] und BIO-Labels einschließlich `O`. |
| `embedding` | Ein bereits zusammengefasster Vektor mit Form [1, Dimension] und maximal 8.192 Werten. |

Der ONNX-Graph braucht `input_ids` und kann `attention_mask` und `token_type_ids` übernehmen. Zulässig sind Int32 oder Int64 mit einer variablen Sequenzlänge. Die konfigurierbare Obergrenze beträgt 4.096 Tokens. Das Modell muss den kurzen englischen Aufwärmtext verarbeiten können. Die ONNX-Datei darf höchstens 1,8 Milliarden Bytes umfassen, das gesamte Modell höchstens 1,9 Milliarden Bytes. Yandere ist ein reservierter Modellname.

```powershell
& $tax --timeout 180s -- python.exe hosting/publish.py --name kuudere --version 1.0.0 --folder .\model-kuudere
& $tax --timeout 900s -- python.exe hosting/publish.py --name kuudere --version 1.0.0 --folder .\model-kuudere --upload
& $tax --timeout 180s -- powershell.exe -NoProfile -File hosting/client.ps1 -Refresh
& $tax --timeout 480s -- powershell.exe -NoProfile -File hosting/client.ps1 -File .\example.txt -Model kuudere -Attempts 12
```

Diese Befehle sind ein Beispiel für ein eigenes, bereits exportiertes Modell. `--default` macht ein Modell zum Standard. Ohne diesen Schalter bleibt der bisherige Standard eingetragen. Das Studio lädt jeweils ein aktives Modell und wechselt bei Bedarf. Während des Ladens können kurzzeitig zwei Versionen im Speicher liegen. Gleichzeitige Scans werden mit HTTP 429 abgewiesen. Die gespeicherten Dateien verbleiben im lokalen Cache des Containers bis zu dessen Austausch.

## Wann das Studio aktualisiert werden muss

Nur Änderungen am Server, der Rust-Vorverarbeitung, der unterstützten Architektur oder den Bibliotheken benötigen einen neuen Container. Die Docker-Laufzeit verwendet Port 7860, zwei virtuelle CPU-Kerne und 16 GB RAM. Der Git-Upload aktualisiert ausschließlich das eigenständige Dockerfile im bestehenden Repository.

```powershell
& $tax --timeout 300s -- cargo.exe build --release --locked --manifest-path text-view/Cargo.toml
& $tax --timeout 60s -- python.exe hosting/package.py
& $tax --timeout 420s -- python.exe tests/studio.py
if ($LASTEXITCODE -ne 0) { throw 'Runtime test failed' }
& $tax --timeout 300s -- python.exe hosting/deploy.py --push
if ($LASTEXITCODE -ne 0) { throw 'Push failed' }
& $tax --timeout 90s -- python.exe hosting/studio_status.py --deploy
& $tax --timeout 90s -- python.exe hosting/studio_status.py --build
& $tax --timeout 300s -- python.exe hosting/check_studio.py --status --scan
```

Das Studio liest bei Anfragen frühestens nach fünf Minuten wieder den Katalog. Ein privates `POST /api/inference?refresh=1` stößt die Prüfung vorzeitig an. Die Dateien werden über ihre Größe und SHA-256 kontrolliert, anschließend startet ein Probelauf. Bei einem fehlgeschlagenen Wechsel bleibt ein bereits geladenes Modell aktiv. Der Bucket und sein Herausgeber sind die Vertrauensbasis. Prüfsummen allein bestätigen die Identität eines Herausgebers nicht.

**Kein Minutentakt im Leerlauf.** Im gewählten [Vercel-Hobby-Tarif](https://vercel.com/docs/schedules/cron-jobs/manage-cron-jobs) sind geplante Funktionen höchstens einmal täglich vorgesehen. Es läuft kein künstlicher Dauerverkehr. Nach einer Pause kann das Studio einen Kaltstart oder einen Start im ModelScope-Dashboard benötigen.

Weitere Grundlagen stehen in der [Bucket-Dokumentation](https://huggingface.co/docs/huggingface_hub/en/guides/buckets) und im [ModelScope-Deploy-Schema](https://www.modelscope.ai/api/v1/studios/deploy_schema.json).
