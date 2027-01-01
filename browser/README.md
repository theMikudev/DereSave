# DereSave ai · Yandere for skills

Unzip the archive and run it with Node.js 22 or later. No npm install is needed.

```sh
node run.mjs SKILL.md
node run.mjs --offline SKILL.md
node run.mjs --offline SKILL.md "Organize notes"
```

On first use the runner fetches the pinned multilingual base and tokenizer directly from Hugging Face, checks their SHA-256 digests and caches them under `~/.cache/deresave` or `$XDG_CACHE_HOME/deresave`. The two upstream files total about 128 MB. Use the offline option for subsequent air-gapped checks. The document and optional purpose stay on this device. The runner reads a single UTF-8 file, up to 16 KiB, and an optional purpose up to 1 KiB. It never executes the file. The command line uses CPU WebAssembly. WebGPU is available through the web playground on compatible devices.

The archive contains only the Yandere skill adjustments, prediction heads and local runtime. Each transformer matrix in `weights.safetensors` is an INT8 training delta relative to the original frozen model. Multiply each row by the adjacent `.step` scale before adding it to the dequantized base matrix. Other layer updates and classifiers are float32. The base encoder and tokenizer are not included. The original source fingerprint, version and thresholds are in `config.json`. This is a compact inference build of the public release. Results can differ from the full-precision server benchmarks.

JSON findings use zero-based Unicode code points with an exclusive end. The optional context contains earlier ranges in this document. Review the surrounding text before acting. An empty list cannot establish that an instruction is safe. An incomplete result means part of the text could not be assessed reliably.

## Deutsch

ZIP entpacken und im entpackten Ordner mit Node.js ab Version 22 ausführen. Beim ersten Aufruf werden das Basismodell und der Tokenizer direkt von Hugging Face geladen und anhand ihrer Prüfsummen verifiziert. Danach arbeitet `node run.mjs --offline SKILL.md` ohne Netzwerk. Der Text bleibt lokal. Die Ausgabe enthält Fundstellen in Unicode-Codepunkten, jeweils vom Start bis vor das Ende. Die kompakte Fassung kann von den Messwerten der Serverversion abweichen. Ein leerer Befund ist keine Sicherheitsgarantie.
