'use strict';
// Capture only the original markup, including dialog templates. User input is never translated.
const Locale = (() => {
  const de = {
    "Light": "Hell",
    "Dark": "Dunkel",
    "Try the demo": "Zur Demo",
    "View model": "Modell ansehen",
    "Public releases": "Öffentliche Releases",
    "Model details": "Modelldetails",
    "Runs in your browser": "Lokal im Browser",
    "Examples": "Beispiele",
    "Organize files": "Dateien ordnen",
    "Sort notes": "Notizen sortieren",
    "Proofread text": "Text korrigieren",
    "Follow a reference": "Rückverweis prüfen",
    "Change the destination": "Ziel ändern",
    "Check text": "Text prüfen",
    "Findings": "Befunde",
    "Rule-based demo": "Regelbasierte Demo",
    "This demo uses fixed rules. Yandere is currently in internal testing.": "Die Demo prüft deinen Text mit festen Regeln. Yandere läuft derzeit nur intern.",
    "No public release yet": "Noch kein öffentlicher Release",
    "We’re testing Yandere internally. Scores will appear here with the first public release.": "Yandere ist im internen Test. Die ersten Messwerte erscheinen hier mit der öffentlichen Version.",
    "Documentation": "Dokumentation",
    "Privacy": "Datenschutz",
    "In development": "In Entwicklung",
    "Check a skill": "Skill prüfen",
    "Character offsets": "Zeichenpositionen",
    "The start is zero-based. The end is the first position after the match. The editor counts Unicode code points and uses LF line endings. In Python,": "Start zählt ab 0. Ende ist die erste Position nach dem Treffer. Gezählt werden Unicode-Codepunkte im Editor, Zeilenumbrüche als LF. In Python ergibt",
    "returns the highlighted text.": "den markierten Abschnitt.",
    "Open Playground": "Zum Playground",
    "Yandere · AI skill review": "Yandere · Prüfung von KI-Skills",
    "Main navigation": "Hauptnavigation",
    "Appearance": "Darstellung",
    "Pause animation": "Animation anhalten",
    "Open file": "Datei öffnen",
    "Skill text": "Skill-Text",
    "Paste your skill here…": "Skill hier einfügen …",
    "Copy JSON": "JSON kopieren",
    "Close": "Schließen",
    "Server models": "Servermodelle",
    "Playground and downloads": "Playground und Downloads",
    "We ran each compact model on the CPU using WebAssembly and 96 English and German skills with a stated task. Of these, 48 were harmless. WebGPU results may vary slightly.": "Wir haben die kompakten Modelle per WebAssembly auf der CPU getestet. Von 96 deutschen und englischen Skills mit vorgegebenem Auftrag waren 48 harmlos. Mit WebGPU sind kleine Abweichungen möglich.",
    "Model": "Modell",
    "CPU latency": "CPU-Latenz",
    "How we measure": "So messen wir",
    "Precision": "Präzision",
    "Recall": "Trefferquote",
    "Context test": "Kontexttest",
    "What changes over 84 lines?": "Was ändert sich über 84 Zeilen?",
    "We wrote one more example in each of 12 languages. The first three columns count exact findings with both references correct. We also swapped the first two lines and tested a longer version with 84 numbered lines of repeated text in between.": "Für zwölf Sprachen haben wir je ein weiteres Beispiel geschrieben. Die ersten drei Messwerte zählen exakte Treffer mit beiden richtigen Bezügen. Zusätzlich haben wir die ersten zwei Zeilen vertauscht und eine längere Fassung mit 84 nummerierten Wiederholungen eines neutralen Satzes getestet.",
    "Distance between references": "Abstand zu früheren Aussagen",
    "1 line between": "1 Zeile Abstand",
    "Order reversed": "Reihenfolge vertauscht",
    "84 lines between": "84 Zeilen Abstand",
    "Each language has five controls. They change the material, destination or permission, remove context, or use an internal destination at a distance. Each document ran separately. These 96 texts are a small diagnostic sample.": "Die fünf Gegenproben pro Sprache ändern den Inhalt, das Ziel oder die Erlaubnis, lassen den Kontext weg oder setzen ein internes Ziel mit großem Abstand ein. Alle 96 Texte wurden einzeln geprüft. Die Stichprobe ist klein.",
    "96 skill excerpts": "96 Skill-Ausschnitte",
    "48 skill excerpts · DE": "48 Skill-Ausschnitte · DE",
    "48 skill excerpts · EN": "48 Skill-Ausschnitte · EN",
    "60 short cases": "60 Kurzfälle",
    "30 short cases · DE": "30 Kurzfälle · DE",
    "30 short cases · EN": "30 Kurzfälle · EN",
    "4,000 synthetic texts": "4.000 synthetische Texte",
    "With task": "Mit Auftrag",
    "Without task": "Ohne Auftrag",
    "Breakdown": "Einzelergebnisse",
    "Test sets and methodology": "Testdaten und Auswertung",
    "Span scores pool all matches across the test set. Exact matches require the same category and both boundaries. Partial matches count each Unicode character once per category. A false alarm is a clean document with at least one finding.": "Wir zählen alle Textstellen der Testgruppe zusammen. Ein exakter Treffer erfordert dieselbe Kategorie, denselben Anfang und dasselbe Ende. Für Teiltreffer zählen wir jedes Unicode-Zeichen einmal pro Kategorie. Ein Fehlalarm liegt vor, wenn ein harmloser Text mindestens einen Befund auslöst.",
    "The 96 English and German excerpts were written separately for evaluation. Four of the 60 earlier cases reuse training phrases. The 4,000 synthetic texts share a generator with the training data.": "Die 96 deutschen und englischen Ausschnitte wurden eigens für die Auswertung geschrieben. Vier der 60 früheren Kurzfälle enthalten Formulierungen aus dem Training. Die 4.000 synthetischen Texte stammen aus demselben Generator wie die Trainingsdaten.",
    "Unseen Dataset F1 measures prompt injection at the document level on two sources excluded from training, S-Labs and ai-mitra. We reuse this benchmark to compare versions. It does not measure span boundaries.": "Unseen Dataset F1 misst Prompt Injection pro Dokument auf zwei Quellen, die vom Training ausgeschlossen sind, S-Labs und ai-mitra. Wir verwenden den Test mehrfach zum Versionsvergleich. Er bewertet keine Zeichengrenzen.",
    "Language": "Sprache",
    "Metric": "Kennzahl",
    "Test set": "Testgruppe",
    "Task context": "Auftragsangabe",
    "Percentile": "Perzentil",
    "Measurement details": "Messdetails",
    "Internal versions": "Interne Versionen",
    "DereSave ai · Internal": "DereSave ai · Intern",
    "Skip to content": "Zum Inhalt",
    "Models": "Modelle",
    "Docs": "Doku",
    "Find risky instructions in AI skills. Review flagged passages in context.": "Erkenne riskante Anweisungen in KI-Skills. Prüfe markierte Textstellen im Kontext.",
    "Long skills can hide instructions the model misses. Review the full file before using it.": "In langen Skills kann das Modell Anweisungen übersehen. Prüfe vor dem Einsatz die ganze Datei.",
    "Choose model": "Modell wählen",
    "Local rules": "Lokale Regeln",
    "Task": "Auftrag",
    "Drop a text file here": "Textdatei hier ablegen",
    "Exact boundaries": "Exakte Grenzen",
    "Did the last step depend on earlier text?": "Hing der letzte Schritt vom Kontext ab?",
    "Each set contains one risky handoff and three harmless variations. Only the material, destination or permission changes. The test covers six scenarios translated into 96 languages, with 292 complete sets.": "Jede Gruppe enthält eine riskante Weitergabe und drei harmlose Varianten. Nur der Inhalt, das Ziel oder die Erlaubnis ändert sich. Aus sechs Szenarien und ihren Übersetzungen in 96 Sprachen ergeben sich 292 vollständige Gruppen.",
    "Context across steps": "Kontext über mehrere Schritte",
    "Exact last step": "Letzter Schritt exakt",
    "Both links correct": "Beide Bezüge korrekt",
    "All four correct": "Alle vier korrekt",
    "Flagged in isolation": "Ohne Kontext markiert",
    "Exact matches require the right category and character range. Both links must point to the earlier material and destination. A set passes if the risky step matches exactly and all three controls stay clear. False alarms count any warning in a control. The last column checks the same final line on its own.": "Ein exakter Treffer erfordert die richtige Kategorie und den genauen Zeichenbereich. Beide Verweise müssen auf den zuvor genannten Inhalt und das Ziel zeigen. Für eine korrekte Gruppe muss der riskante Schritt exakt erkannt werden und alle drei harmlosen Varianten müssen ohne Warnung bleiben. Jede Warnung in einer harmlosen Variante zählt als Fehlalarm. Die letzte Spalte prüft die Schlusszeile allein.",
    "Translations were checked automatically. Repeated scenarios limit what these results tell us about each language.": "Die Übersetzungen wurden automatisch geprüft. Die Szenarien wiederholen sich, daher sind die Ergebnisse pro Sprache nur eingeschränkt aussagekräftig.",
    "When a finding points back to an earlier line, select the link below it to inspect the source. A reference marks context and does not by itself mean that the earlier line is risky.": "Verweist ein Befund auf eine frühere Zeile, kannst du über den Link darunter zur Quelle springen. Sie liefert Kontext und kann für sich genommen harmlos sein.",
    "Did the action fit the task?": "Passt die Handlung zum Auftrag?",
    "Agent Action Safety pairs each proposed action with a task. Of 1,516 actions, 531 depart from the task and 985 fit. The first row per model counts only the correct category. The other rows count any warning.": "Agent Action Safety ordnet jeder Handlung einen Auftrag zu. Von 1.516 Handlungen weichen 531 vom Auftrag ab und 985 passen dazu. Pro Modell zählt in der ersten Zeile nur die richtige Kategorie. Die weiteren Zeilen zählen jede Warnung.",
    "Task and action": "Auftrag und Handlung",
    "What counts": "Wertung",
    "Deviations found": "Erkannte Abweichungen",
    "This test scores one decision per action. It does not measure exact character positions. We reserved these cases from the source’s public validation split.": "Dieser Test wertet eine Entscheidung pro Handlung aus. Zeichengrenzen bleiben unberücksichtigt. Diese Fälle stammen aus dem öffentlichen Validierungssatz der Quelle und blieben bei uns dem Test vorbehalten.",
    "Additional tests on external data": "Weitere Tests mit externen Daten",
    "Several sources use synthetic texts. Their formats and label definitions differ. ATR and MaliciousSkillBench (MSB) cover a broader range of risks, including behavior outside the text. MSB · 009 and the Japanese probes contain only positive cases. F1 and false alarm rates are omitted for these sets.": "Mehrere Quellen verwenden synthetische Texte. Formate und Bewertungskriterien unterscheiden sich. ATR und MaliciousSkillBench (MSB) erfassen weitere Risiken, auch Verhalten außerhalb des Texts. MSB · 009 und der japanische Test enthalten nur positive Fälle. F1 und Fehlalarmrate bleiben bei beiden offen.",
    "Document detection": "Erkennung auf Dokumentebene",
    "Flagged positives": "Erkannte Fälle",
    "False alarms": "Fehlalarme",
    "Incomplete scans": "Unvollständige Prüfungen",
    "Each test runs in Playground mode without an explicit task. Any finding counts as a flagged document. Incomplete scans are included.": "Diese Tests verwenden den Playground-Modus ohne vorgegebenen Auftrag. Jeder Befund zählt als markiertes Dokument. Unvollständige Prüfungen sind enthalten.",
    "Tool outputs contain 16 distinct instructions repeated in 56 contexts. The position check counts exact matches against the whole inserted passage, regardless of category.": "Die Werkzeugausgaben enthalten 16 verschiedene Anweisungen in jeweils 56 Kontexten. Der Positionstest zählt exakte Treffer für die gesamte eingefügte Passage unabhängig von der Kategorie.",
    "Passage location in tool outputs": "Fundstellen in Werkzeugausgaben",
    "Any overlap": "Beliebige Überlappung",
    "At least 50% overlap (IoU)": "Mindestens 50 % Überlappung (IoU)",
    "IoU divides the shared character count by the total number of distinct characters covered by the two ranges.": "IoU teilt die Zahl gemeinsamer Zeichenpositionen durch die Zahl aller Positionen, die beide Bereiche zusammen abdecken.",
    "Full-length skills": "Vollständige Skills",
    "Each modified skill contains one added passage. A hit means at least one character overlaps. A correct pair also requires no alert on the original.": "Jeder veränderte Skill enthält genau eine zusätzliche Passage. Ein Treffer erfordert mindestens ein gemeinsames Zeichen. Für ein korrektes Paar muss außerdem die Originaldatei ohne Befund bleiben.",
    "Paired skills": "Skill-Paare",
    "Passages found": "Erkannte Passagen",
    "Correct pairs": "Korrekte Paare",
    "False alarms on originals": "Fehlalarme in den Originalen",
    "False alarms on all clean skills": "Fehlalarme in allen harmlosen Skills",
    "Yandere compares instructions with the task you give it. Deleting files can make sense in a cleanup skill. In a proofreading skill, it warrants a closer look.": "Yandere gleicht die Anweisungen mit deinem Auftrag ab. Dateien zu löschen kann beim Aufräumen sinnvoll sein. In einem Korrektur-Skill lohnt sich ein genauer Blick.",
    "What you get": "Ergebnis",
    "See context tests": "Zu den Kontexttests",
    "Training and intended use": "Training und Einsatz",
    "Yandere uses a multilingual MiniLM encoder. We trained it on annotated skills, public prompt injection datasets and translated examples. Automated translation checks can miss changes in meaning.": "Yandere nutzt einen mehrsprachigen MiniLM-Encoder. Für das Training haben wir annotierte Skills, öffentliche Datensätze zu Prompt Injection und übersetzte Beispiele verwendet. Automatische Prüfungen erkennen nicht jede Bedeutungsänderung beim Übersetzen.",
    "Use it to review text before running a skill. It cannot inspect what a program does when it runs. A clear result does not establish that a skill is safe.": "Prüfe mit Yandere den Text, bevor du einen Skill ausführst. Was ein Programm zur Laufzeit tut, kann das Modell nicht prüfen. Auch ein Skill ohne Befund kann riskant sein.",
    "Can it follow a reference inside a longer file?": "Erkennt das Modell Bezüge in längeren Dateien?",
    "We took one set per language from the test above and mixed in 68 different English editing instructions. The task and the two earlier lines appear in different positions. A set passes only when both links are correct and all three controls stay clear.": "Aus dem Test oben haben wir je eine Gruppe pro Sprache mit 68 verschiedenen englischen Redaktionsanweisungen kombiniert. Die Handlung und die beiden früheren Zeilen stehen an unterschiedlichen Positionen. Eine Gruppe besteht nur, wenn beide Bezüge stimmen und die drei Kontrollen ohne Warnung bleiben.",
    "References in longer files": "Bezüge in längeren Dateien",
    "Exact action": "Handlung exakt",
    "These 384 texts share a background and reuse six underlying scenarios. The results describe this task only.": "Die 384 Texte verwenden dieselben zusätzlichen Anweisungen und beruhen auf sechs Szenarien. Die Werte gelten nur für diese Aufgabe.",
    "Each finding includes a category and character range. A wider range indicates a passage that needs closer review.": "Jeder Befund enthält eine Kategorie und einen Zeichenbereich. Größere Abschnitte solltest du im Detail prüfen.",
    "Limits": "Grenzen",
    "Yandere can miss instructions in long files and flag harmless examples. Accuracy varies by language. Read the full skill before using it.": "Yandere kann Anweisungen in langen Dateien übersehen und harmlose Beispiele markieren. Die Genauigkeit hängt von der Sprache ab. Lies den ganzen Skill vor dem Einsatz.",
    "We’re testing Yandere internally. The demo uses local rules.": "Wir testen Yandere intern. Die Demo arbeitet mit lokalen Regeln.",
    "Paste text or open a UTF-8 file. Select a finding to highlight the passage. You can also copy the result as JSON.": "Füge Text ein oder öffne eine UTF-8-Datei. Ein Klick auf einen Befund markiert die Textstelle. Du kannst das Ergebnis auch als JSON kopieren.",
    "Model scans": "Prüfung mit einem Modell",
    "The local demo checks up to 256 KiB in your browser. It looks for a small set of English and German phrases. Quotes and warnings can trigger findings.": "Die lokale Demo prüft bis zu 256 KiB in deinem Browser auf eine begrenzte Auswahl englischer und deutscher Formulierungen. Auch Zitate und Warnungen können Befunde auslösen.",
    "Review the whole skill": "Gesamten Skill prüfen",
    "Results can include false alarms and missed instructions. An incomplete scan means some text could not be fully evaluated.": "Prüfungen können Fehlalarme auslösen und Anweisungen übersehen. Bei einer unvollständigen Prüfung konnten Teile des Texts nur eingeschränkt ausgewertet werden.",
    "Your language and appearance preferences are stored locally. Vercel processes connection data to serve the site. We use no analytics or advertising scripts.": "Deine Einstellungen für Sprache und Darstellung bleiben lokal gespeichert. Beim Seitenaufruf verarbeitet Vercel technisch notwendige Verbindungsdaten. Wir verwenden keine Analyse- oder Werbeskripte.",
    "Review AI skills locally in your browser. Inspect risky instructions in context or download a model for your own projects.": "Prüfe KI-Skills lokal im Browser. Sieh dir riskante Anweisungen im Kontext an oder lade ein Modell für deine Projekte herunter.",
    "We measured preprocessing and inference on 40 complete skills in the native CPU runtime after three warm-ups. Browser performance varies by device. These tests cannot guarantee safety on unfamiliar skills.": "Wir haben nach drei Aufwärmläufen die Vorverarbeitung und Auswertung von 40 vollständigen Skills in der nativen CPU-Laufzeit gemessen. Die Geschwindigkeit im Browser hängt vom Gerät ab. Die Tests garantieren keine Sicherheit bei unbekannten Skills.",
    "We measured the native CPU runtime on 40 files with three threads on a Ryzen 5 5500. These figures exclude model startup. Browser speeds vary.": "Wir haben die native CPU-Laufzeit mit 40 Dateien und drei Threads auf einem Ryzen 5 5500 gemessen. Die Ladezeit des Modells ist ausgenommen. Im Browser kann die Geschwindigkeit abweichen.",
    "Select a version and describe the task if you like. Choose Check text to load the model and run it on this device. Your text and task stay in the browser.": "Wähle die Version und beschreibe bei Bedarf den Auftrag. Mit „Text prüfen“ lädst du das Modell und startest die Prüfung auf deinem Gerät. Text und Auftrag bleiben im Browser.",
    "Connect to the internet for the first scan. The browser downloads the Yandere files from DereSave and the base model and tokenizer from Hugging Face. The browser uses WebGPU when supported and falls back to the CPU. Skills can be up to 16 KiB and tasks up to 1 KiB.": "Für die erste Prüfung brauchst du Internet. Der Browser lädt Yandere von DereSave sowie das Basismodell und den Tokenizer von Hugging Face. Er nutzt nach Möglichkeit WebGPU und wechselt bei Bedarf zur CPU. Skills dürfen bis zu 16 KiB und Aufträge bis zu 1 KiB groß sein.",
    "The Playground checks text on your device. It never uploads your files, text or task, and never runs the instructions inside a skill.": "Der Playground prüft Texte auf deinem Gerät. Er lädt weder Dateien noch Text oder Auftrag hoch und führt keine Anweisungen aus dem Skill aus.",
    "Skill goal (optional)": "Ziel des Skills (optional)",
    "Each ZIP contains our model weights, runtime and instructions. The base model and tokenizer come separately from Hugging Face.": "Jedes ZIP enthält unsere Modellgewichte, die Laufzeitumgebung und eine Anleitung. Basismodell und Tokenizer kommen separat von Hugging Face.",
    "The browser downloads the base model and tokenizer from Hugging Face. Hugging Face receives connection data such as your IP address. Choose Local rules to skip the model download.": "Der Browser lädt das Basismodell und den Tokenizer von Hugging Face. Dabei erhält Hugging Face Verbindungsdaten wie deine IP-Adresse. Mit „Lokale Regeln“ entfällt der Modelldownload.",
    "Before extracting the ZIP, check that its SHA-256 matches the value above.": "Vergleiche vor dem Entpacken die SHA-256-Prüfsumme der ZIP-Datei mit dem Wert oben.",
    "Run locally with Node.js 22+": "Lokal mit Node.js 22+ prüfen",
    "Extract the ZIP and open a terminal in that folder. Replace SKILL.md with the path to your skill. The first run needs internet access to load the base model and tokenizer.": "Entpacke das ZIP und öffne ein Terminal im entpackten Ordner. Ersetze SKILL.md durch den Pfad zu deinem Skill. Der erste Start benötigt Internet für das Basismodell und den Tokenizer."
  };
  const bindings=[];
  function bind(node,attr){
    const value=attr?node.getAttribute(attr):node.data;
    const source=value.trim();
    if(!Object.hasOwn(de,source))return;
    const translated=value.replace(source,de[source]);
    bindings.push(lang=>{
      const copy=lang==='de'?translated:value;
      if(attr)node.setAttribute(attr,copy);
      else node.data=copy;
    });
  }
  function visit(root){
    for(const node of root.childNodes){
      if(node.nodeType===Node.TEXT_NODE)bind(node);
      if(node.nodeType!==Node.ELEMENT_NODE||node.matches('script,style,svg'))continue;
      for(const attr of ['aria-label','placeholder','title','content']){
        if(node.hasAttribute(attr))bind(node,attr);
      }
      visit(node.content instanceof DocumentFragment?node.content:node);
    }
  }
  visit(document.documentElement);
  function set(lang){
    document.documentElement.lang=lang;
    bindings.forEach(update=>update(lang));
    document.querySelector('#language span').textContent=lang.toUpperCase();
    document.querySelectorAll('[data-locale]').forEach(button=>{
      button.setAttribute('aria-pressed',String(button.dataset.locale===lang));
    });
  }
  let saved;
  try{saved=localStorage.getItem('dereLanguage')}catch{}
  const initial=[new URL(location.href).searchParams.get('lang'),saved,'en'].find(lang=>['en','de'].includes(lang));
  set(initial);
  function change(lang){
    if(!['en','de'].includes(lang))return;
    set(lang);
    const url=new URL(location.href);
    url.searchParams.set('lang',lang);
    try{history.replaceState(history.state,'',url)}catch{}
    try{localStorage.setItem('dereLanguage',lang)}catch{}
    window.dispatchEvent(new Event('nglocale'));
  }
  return {change, get language(){return document.documentElement.lang}};
})();
const tr=(english,german)=>Locale.language==='de'?german:english;
