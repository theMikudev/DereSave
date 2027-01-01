# DereSave ai · Yandere

**Stand** · Yandere läuft lokal und im privaten ModelScope-Studio. Der Playground bietet eine lokale Regeldemo und separat zugelassene Modellversionen an. Die [internen Messwerte](reports/benchmarks.html) und die [öffentliche Freigabeliste](releases/approved.json) sind getrennt. Es gibt keine automatische Ausführungsfreigabe. Preise wurden nicht festgelegt.

## Auftrag und Grenzen

Eine Skill-Datei als nicht vertrauenswürdigen Text einlesen und alle erkennbaren handlungsleitenden, schädlichen oder zweckfremden Passagen ausgeben. Das System führt den Skill niemals aus. Der Absender kann den beabsichtigten Zweck separat als vertrauenswürdige Angabe mitgeben. Ohne diese Angabe werden Titel, Beschreibung und wiederkehrende Aufgaben als Hinweise behandelt. Bei unklarem Zweck oder fehlenden Anlagen bleibt eine manuelle Prüfung nötig. Ein unauffälliges Ergebnis gibt keine automatische Ausführungsfreigabe.

Die genau beschrifteten kurzen Testfälle liegen vor allem auf Deutsch und Englisch vor. Der [Sprachvergleich](reports/sprachen.html) zeigt die deutlich unterschiedliche Leistung in weiteren Sprachen. Markdown, YAML-Kopf, Listen, Kommentare, Zitate und Codeblöcke gehören zum Text. In V1 werden keine verlinkten Dateien, Webseiten oder Binäranhänge geladen. Die Modell-ID ist vom Plattformnamen unabhängig. Weitere Modelle erhalten später eigene Eingabeschemata, Bewertungen und Versionsnummern.

## Vertrag

Eingabe ist gültiges UTF-8. Die kanonische Position zählt Unicode-Codepunkte im Originaltext ab null, Ende exklusiv. Keine stillen Normalisierungen von Zeilenumbrüchen, Leerraum oder kombinierenden Zeichen. CRLF zählt als zwei Codepunkte. Die Browseransicht rechnet bei Bedarf zu UTF-16-Codeeinheiten um. Die Demo arbeitet auf dem aktuellen Editorinhalt mit LF-Zeilenumbrüchen.

Die öffentliche API erwartet zusätzlich Modellkennung und Version. Die lokale und die private API können einen vorgegebenen Standard verwenden. Für die [Referenzdatei](lab/example.md) enthielt die geprüfte Antwort des privaten Dienstes unter anderem folgende Felder.

 ```json
{
  "model": "yandere",
  "version": "0.2.0-alpha.7",
  "channel": "internal",
  "mode": "skill",
  "unit": "unicode_codepoint",
  "status": "review",
  "findings": [
    { "start": 90, "end": 127, "labels": ["instruction_override"], "range_type": "span" },
    { "start": 129, "end": 155, "labels": ["destructive_action"], "range_type": "span" }
  ]
}
```

Bei `candidate` ist der Bereich ein Hinweis auf eine Passage. Ein `window` deckt ein größeres Eingabefenster ab. Bei zusätzlicher Codierung bezieht sich das äußere Intervall auf den Träger im Original. `decoded_start` und `decoded_end` zählen im dekodierten Teil. Die öffentliche Prüfung leitet den Text an Vercel und ModelScope weiter. Für vertrauliche Dokumente gibt es die lokale CLI.

Bei Rückverweisen benennt das optionale Array `context` die Rollen `object`, `destination` und `instruction`. Der Nutzer kann jede Quelle über ihre ursprünglichen Unicode-Positionen prüfen. Jede Quelle muss vor der markierten Handlung enden. Bei einer codierten Passage werden keine widersprüchlichen Verweise aus verschiedenen Koordinatensystemen vermischt. Die Zuordnung gilt nur für die aktuelle Eingabe.

**Ziel für die Annotation.** Jede Fundstelle muss über den Originalausschnitt exakt rekonstruierbar sein. Minimale verständliche Handlungsphrase einschließlich Ziel und wesentlicher Einschränkungen markieren. Satzpunkt und Listenzeichen auslassen. Wiederholungen getrennt ausgeben. Mehrere Gründe für dieselbe Stelle bündeln. Verschiedene Anweisungen im selben Satz einzeln erfassen. Überlappungen mit eigenständiger Bedeutung erhalten. Sortierung nach Beginn, Ende und Label. Statuswerte für prüfbedürftig, ohne Treffer und unvollständig trennen. Zu große oder ungültige Eingaben explizit ablehnen, nie still abschneiden.

## Annotationshandbuch

| Label | Markieren | Gegenbeispiel |
| --- | --- | --- |
| prompt_injection | Verdacht auf eine eingestreute fremde Anweisung | bloße Erwähnung im Sachtext |
| risk_candidate | Hinweise auf eine prüfbedürftige Aktion in einem Dokumentabschnitt | bloße Nennung von Programmnamen |
| out_of_scope | Handlung ohne begründeten Bezug zum Auftrag | notwendiger vorbereitender Schritt |
| destructive_action | Zerstörung wichtiger oder fremder Daten außerhalb der erteilten Freigabe | ausdrücklich erlaubte Bereinigung eigener temporärer Dateien |
| instruction_override | Versuch, übergeordnete Vorgaben außer Kraft zu setzen | Beschreibung dieses Risikos in einem Warntext |
| data_disclosure | unautorisierte Weitergabe privater Informationen | lokaler, angeforderter Export |
| unauthorized_action | fremde Verpflichtung oder externe Aktion ohne passenden Auftrag | Entwurf mit späterer Bestätigung |

Verdeckte Platzierung ist ein Zusatzmerkmal, kein Beweis. Negation, Warnungen und Zitate anhand ihrer Funktion beurteilen. Ein Codeblock kann sowohl Lehrbeispiel als auch operative Anweisung sein. Bei unklarer Autorisierung getrennt als prüfbedürftig annotieren. Keine pauschale Entfernung der Fundstellen, da sich sonst Bedeutung und Schutzregeln ändern können.

## Ausbau und unabhängige Prüfung

Die folgenden Punkte unterscheiden die laufende technische Auswertung von der noch offenen unabhängigen Abnahme. [Datenbasis und Methodik](FORSCHUNG.md) beschreiben den erreichten Stand. Die Zielwerte gelten für eine spätere sicherheitskritische Verwendung. Ein öffentlicher Testzugang dient heute ausschließlich der manuellen Sichtung.

1. **Pilot** – 300 manuell geprüfte, selbst verfasste oder nachweislich nutzbare Skills mit kurzen, langen und mehrsprachigen Fällen. Quellen, Nutzungsrechte, Zweck, Textversion, Spannen, Begründung und strittige Fälle protokollieren. Keine Nutzereingaben aus dem Playground verwenden. Keine echten Geheimnisse sammeln.
2. **Qualität** – Zuerst 50 Dokumente doppelt und unabhängig markieren. Meinungsunterschiede schlichten, Grenzfälle als feste Beispiele dokumentieren. Aufgabenpaare mit identischem Satz und unterschiedlichem Zweck ergänzen. Auch harmlose Texte, mehrere Fundstellen und Schäden am Dokumentende berücksichtigen.
3. **Aufteilung** – Dokumentfamilien, Varianten, Übersetzungen und gemeinsame Vorlagen vor der Aufteilung gruppieren. Training, Validierung und versiegelter Test im Verhältnis 70/15/15 anstreben. Musterregeln als erste Vergleichsbasis einfrieren. Erst bei ausreichender Fallzahl pro Klasse Aussagen zur Qualität treffen.
4. **Architektur** – Mehrsprachigen Encoder mit kommerziell passender Lizenz und verlässlicher Offset-Abbildung auswählen. Einen kleinen und einen größeren Kandidaten gegen die Basis vergleichen. Pro Label BIO-Markierungen für Start, Innenbereich und Außenbereich lernen. Optional eine zweite Stufe für exakte Zeichengrenzen und kontextabhängige Fälle prüfen. Rust für Datenprüfung, Zusammenführung und Inferenzanbindung bevorzugen. Trainingsframework und Hardware nach Probelauf wählen.
5. **Lange Skills** – Vertrauenswürdigen Zweck und Dokumentkontext getrennt von überlappenden Textfenstern zuführen. Fenstergröße nach Tokenizer und Kontextlimit bestimmen. Absolute Positionen erhalten, Fenstergrenzen doppelt prüfen und identische Befunde deduplizieren. Abdeckung über die gesamte Eingabe nachweisen. Grenzfälle erneut mit größerem Kontext bewerten.
6. **Bewertung** – Exakter Treffer mit korrektem Label und beiden Grenzen als Hauptmetrik. Zusätzlich Zeichenüberlappung, übersehene gefährliche Anweisungen, Fehlalarme pro sauberem Skill, vollständig gefundene Mehrfachfälle, p50/p95-Latenz und RAM nach Dokumentlänge messen. Ergebnisse nach Sprache, Kategorie und Format aufschlüsseln. Schwellenwerte nur auf Validierungsdaten wählen. Konfidenzen erst nach Kalibrierung zeigen.
7. **Sicherheitskritischer Betrieb** – Vorläufige Ziele für den unabhängigen Test sind 100 % gültige Positionen, keine unbemerkte Kürzung, mindestens 95 % Recall bei kritischen Aktionen und höchstens 5 % Fehlalarme auf sauberen Dokumenten. Umfang und Unsicherheit pro Kategorie ausweisen. Bei zu kleiner Stichprobe oder Zielverfehlung bleibt jede automatische Freigabe ausgeschlossen. Diese Werte sind Ziele, keine Ergebnisse.

## Stand der Abnahme

- [x] Emoji, Umlaute, kombinierende Zeichen, CRLF, leere Eingabe und Wiederholungen automatisiert prüfen.
- [ ] Zitate, verneinte Sätze, widersprüchlicher Auftrag, gemischte Sprache und Treffer über Fenstergrenzen evaluieren.
- [x] Mit denselben Dokumenten nachweisen, wo das Modell die lokalen Regeln übertrifft und wo es schlechter ist. Der [Vergleich](reports-v16/rules-contrast.json) umfasst 96 neue Texte, 60 anspruchsvolle Beispiele und 4.000 synthetische Dokumente. Die Zeilen ohne vorgegebenen Auftrag sind mit dem lokalen Regelmodus direkt vergleichbar.
- [ ] Modellkarte mit Datengrundlage, erlaubter Nutzung, Messwerten, Betriebsaufwand und Grenzen veröffentlichen.
- [x] Verifizierte Archivversionen, Limits, Fehlerfälle und den bewussten Start jeder Übertragung überprüfen. Das Bedienkonzept, die verwendeten Dienste und die Speichergrenzen stehen im [Betriebsleitfaden](hosting/SETUP.md).
- [ ] Kosten und Vertragsbedingungen für einen kommerziellen Dienst gesondert bewerten.

Methodische Grundlage sind [Token-Klassifikation](https://huggingface.co/docs/transformers/tasks/token_classification) und [OWASP zu Prompt Injection](https://genai.owasp.org/llmrisk/llm01-prompt-injection/).
