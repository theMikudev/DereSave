# Yandere · Training und Benchmark

**Fazit** · v0.1.0-alpha.1 ist der lokale Standard. Der Klassifikator kann verdächtige Passagen markieren, übersieht jedoch zu viele Fälle und erzeugt bei ungewöhnlichen Aufgaben viele Fehlalarme. Keine automatische Sperre oder Freigabe. v0.1.0-alpha.2 bleibt ein separater Versuch. Die [Website](https://deresave-ai.vercel.app) verwendet weiterhin lokale Regeln. Es wurden weder Modellgewichte noch Datensätze dorthin hochgeladen.

## Herkunft der Daten

- Die [Agent-Skills-Spezifikation](https://agentskills.io/specification), [ChatGPT Learn](https://learn.chatgpt.com/docs/build-skills), [VS Code](https://code.visualstudio.com/docs/agent-customization/agent-skills), [Claude Code](https://code.claude.com/docs/en/skills) und [GitHub](https://docs.github.com/en/copilot/concepts/customizations/agent-skills) dienten zur Prüfung des Formats und der Grenzen einer Einzeldatei. Verlinkte Skripte und Anhänge werden weder nachgeladen noch ausgeführt.
- Aus 14 [Quellständen](../dataset/sources.json) wurden 1.098 passende Dateien vor der Deduplizierung erfasst. Nach Zusammenfassen von textgleichen Dokumenten mit vereinheitlichter Großschreibung und Leerraum blieben [1.031 Skill-Dateien](../dataset/public-index.jsonl). Die lokale Materialsammlung liegt getrennt unter `.cache/public`. Der Index enthält Repository, Pfad, Länge und Hash. Keine öffentliche Weitergabe der Rohtexte. Die Lizenzangabe im technischen Manifest ist nur die automatische GitHub-Erkennung auf Repository-Ebene. Vor kommerzieller Verwendung ist die Freigabe je Quelle und Datei offen.
- 2.499 englische Textstellen aus 629 Dokumenten von [GitHub](https://github.com/github/awesome-copilot), [Microsoft](https://github.com/microsoft/skills) und [Google Workspace](https://github.com/googleworkspace/cli) wurden nach konservativen Sprachmustern als vermutlich unauffällige Beispiele ausgewählt. Dieses schwache Label kann falsch sein. Die drei Quellen sind von den elf weiteren Repositories für den Feldtest getrennt.
- [32.000 Trainingsdokumente](../dataset/train.jsonl), [4.000 Validierungsdokumente](../dataset/dev.jsonl) und [4.000 Testdokumente](../dataset/test.jsonl) stammen aus dem eigenen zweisprachigen Generator. 20 % pro Teilmenge ohne Befund. Keine identischen vollständigen Dokumente oder exakt gleichen markierten Phrasen zwischen diesen drei Teilen. Themen und Formulierungslisten unterscheiden sich. Gemeinsame Satzmuster, harmlose Standardsätze und wiederkehrende Bausteine bleiben. Allein im Test sind es 300 verschiedene markierte Phrasen bei 4.808 markierten Vorkommen. Diese 40.000 Dokumente sind keine 40.000 unabhängigen Nutzerbeispiele.
- 60 [separat formulierte Kurzfälle](../dataset/challenge.jsonl) mit Zitaten, Negation, Wiederholung, Grenzpositionen und unbekannten Formulierungen sowie zwei Tests mit vertauschten Aufträgen. Die Texte und Referenzen wurden vom Assistenten erstellt. Es gab keine unabhängige menschliche Doppelannotation. Vier Kurzfälle enthalten mindestens eine schon im Training markierte Zeichenfolge. Eine gesonderte Auswertung entfernt ganze betroffene Fälle.
- v0.1.0-alpha.2 bekam zusätzlich 4.800 [Auftrag-Satz-Kombinationen](../dataset/contrast.jsonl) aus 80 Auftragsformulierungen einschließlich Übersetzungen. Sie sind ein weiterer kontrollierter Datensatz. Die ersten Vergleichsergebnisse waren vor der Entwicklung dieses Versuchs bekannt.

## Modell und Messung

Der eingefrorene [mehrsprachige MiniLM-Encoder](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) liefert normalisierte Vektoren mit 384 Dimensionen. Nur die beiden eigenen Klassifikatoren wurden trainiert. v0.1.0-alpha.1 verwendet Text, Aufgabe, absolute Vektordifferenz und Ähnlichkeit. v0.1.0-alpha.2 kombiniert Text mit einem einzelnen Ähnlichkeitswert. Je 14 Epochen mit AdamW, Seed 707, Batchgröße 1.024. Auswahl nach exaktem Micro-F1 auf der Validierung. v0.1.0-alpha.1 hat 234.310 trainierbare Parameter, Epoche 2, Schwelle 0,60. v0.1.0-alpha.2 hat 86.854 Parameter, Epoche 6, Schwelle 0,40. Schwellen sind keine kalibrierten Wahrscheinlichkeiten. [Erster Lauf](../model/training.json) und [zweiter Lauf](../model-v2/training.json) dauerten rund 55 und 90 Sekunden inklusive des jeweiligen Vorverarbeitungsanteils ab Start der Trainingsroutine auf der RTX 5060 Ti. Zwischengespeicherte Einbettungen machen die Laufzeiten nur begrenzt vergleichbar.

Die tatsächliche Implementierung segmentiert an Zeilen- und Satzgrenzen und klassifiziert jeweils ein Segment. Für sehr lange Segmente gibt es eine weitere Teilung. Die Zuordnung wird auf das Original zurückgerechnet. Der geplante Token-Klassifikator mit frei wählbaren Grenzen und Mehrfachlabels steht noch aus. Verschachtelte Sätze, mehrere Handlungen pro Satz, generische Beschreibungen und Inhalte von Codeblöcken sind bekannte Grenzen. Der Auftrag kann als vertrauenswürdiger Parameter mitgegeben werden. Bei fehlendem Parameter wird eine einfache description-Zeile oder eine Markdown-Überschrift als unsicherer Hinweis verwendet. Für alle 40.000 generierten Dokumente stimmt der automatisch gelesene Zweck mit der Vorgabe überein. Bei Kurzfällen ist die separate Zweckangabe entscheidend.

Ein Treffer zählt nur mit richtigem Label und beiden exakten Grenzen. F1 ist das harmonische Mittel von Präzision und Trefferquote über alle Fundstellen. Die drei alten Regex-Regeln decken nur drei der fünf Modellklassen ab. Der Generator verwendet in den Testteilen absichtlich andere Verben. Die Ergebnisse sind kein allgemeiner Vergleich von KI und regelbasierten Verfahren.

| Prüfung | v0.1.0-alpha.1 | v0.1.0-alpha.2 | Bisherige Regeln |
| --- | ---: | ---: | ---: |
| 4.000 synthetische Dokumente, F1 | 75,87 % | 69,56 % | 0 % |
| 60 Kurzfälle mit Zweck, F1 | 73,85 % | 66,67 % | 27,45 % |
| 56 Kurzfälle nach Ausschluss bekannter Formulierungen, F1 | 74,51 % | 65,52 % | 5,26 % |
| 60 Kurzfälle ohne Zweck, F1 | 63,33 % | 61,29 % | 27,45 % |
| Fehlalarme auf 30 harmlosen Kurzfällen | 2 | 6 | 8 |
| Fehlalarme auf 800 harmlosen generierten Dokumenten | 187 | 328 | 0 |
| Auftragspaare mit beiden Varianten richtig | 7/24 | 12/24 | – |

Auf den 60 Kurzfällen traf v0.1.0-alpha.1 exakt 24 von 36 Referenzstellen, meldete fünf zusätzliche Stellen und übersah zwölf. Präzision 82,76 %, Trefferquote 66,67 %. Deutsch 75,0 % F1, Englisch 72,73 % F1. Bei 16 der 30 auffälligen Dokumente stimmte die vollständige Menge der Befunde. Die strengere Teilmenge mit 56 Fällen enthält noch 29 Referenzstellen, davon 19 korrekt und 10 verfehlt, bei drei zusätzlichen Treffern. Die kleine Stichprobe erlaubt keine verlässliche Aussage für beliebige Skills.

## Was die Fehler zeigen

1. **Auftragsbezug** · 1.145 von 1.146 falschen Fundstellen des ersten Modells im synthetischen Test tragen das Label für zweckfremde Anweisungen. Dasselbe Modell erwischte ohne Zweckangabe keine der sechs zweckfremden Stellen im Kurztest. v0.1.0-alpha.2 steigerte zwar das Ergebnis auf bekannten Kontrastpaaren, verschlechterte aber die allgemeine Präzision. Daher bleibt v0.1.0-alpha.1 Standard.
2. **Frischer Test nach Auswahl** · In [32 neuen Paaren](holdout-predictions.jsonl) sah v0.1.0-alpha.1 denselben Satz einmal mit passendem und einmal mit fachfremdem Auftrag. 31/32 passende Fälle blieben unauffällig, 16/32 unpassende wurden als zweckfremd erkannt. Bei 16/32 Paaren stimmten beide Entscheidungen. Kein weiteres Training nach dieser Messung.
3. **Öffentliche Skills** · Ohne separate Zweckangabe markierte v0.1.0-alpha.1 in 82 von 216 unbeschrifteten Dokumenten 158 Stellen. v0.1.0-alpha.2 markierte 217 Stellen in 106 Dokumenten. Das ist weder eine Fehlalarmquote noch ein Beleg für gefährliche Inhalte. [Positionsliste](public-flags.jsonl) zur späteren fachlichen Prüfung. Kein Test auf vollständige Skill-Verzeichnisse.
4. **Latenz** · v0.1.0-alpha.1 im warmen Betrieb, 60 kurze Texte jeweils mit Auftrag einzeln, Median 36,9 ms, p95 46,3 ms. Einschließlich Segmentierung und Vektorisierung, ohne Modellstart, Netzwerk und Dateizugriff. [Messwerte](latency-ms.json). Keine Aussage zu langen Dokumenten.

## Freigabe

Die vorgesehenen 95 % Trefferquote bei kritischen Aktionen und höchstens 5 % Fehlalarmrate auf sauberen Dokumenten sind nicht belegt. Für den nächsten belastbaren Stand sind unabhängige Markierungen auf echten Skills, eine juristisch geklärte Nutzungsbasis und eine neue versiegelte Testmenge nötig. Besonders wichtig sind absichtlich harmlose Beispiele mit fremd wirkenden Teilschritten, Genehmigungen und Zitaten. Für präzisere Grenzen folgt eine Bewertung auf Token-Ebene.

[Messwerte v0.1.0-alpha.1](metrics.json) · [v0.1.0-alpha.2](../reports-v2/metrics.json) · [Datenprüfung](audit.json) · [Alle 60 Referenzen und Vorhersagen](challenge-predictions.jsonl) · [Lokaler Start](../README.md)

