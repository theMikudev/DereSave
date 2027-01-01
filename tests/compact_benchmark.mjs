// Warm WebAssembly inference for the same 96 labeled, bilingual skill documents.
// Executes the extracted ZIP on the CPU without network, browser or server.
import {readFile,writeFile} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import assert from 'node:assert/strict';
const version=process.argv[2]||'0.3.0';
assert.match(version,/^\d+\.\d+\.\d+$/);
const folder='.cache/browser-check/'+version+'/';
const sha=bytes=>createHash('sha256').update(bytes).digest('hex');
for(const f of ['compute.js','views.js','model.js'])await import(pathToFileURL(resolve(folder,f)));
const config=JSON.parse(await readFile(folder+'config.json'));
assert.equal(config.version,version);
const paths=JSON.parse(await readFile(folder+'upstream.json'));
const encoder=await readFile('.cache/base.onnx'),tokenizer=await readFile('.cache/encoder/tokenizer.json');
assert.equal(sha(encoder),paths.encoder.sha256);assert.equal(sha(tokenizer),paths.tokenizer.sha256);
const bytes=await readFile('dataset/fresh-96.jsonl');
const data=bytes.toString('utf8').trim().split(/\r?\n/).map(s=>JSON.parse(s));
assert.equal(data.length,96);
const weights=await readFile(folder+'weights.safetensors');
assert.equal(sha(weights),config.weights);
const core=await DereCompute.create({wasm:await readFile(folder+'inference.wasm'),upstream:{encoder,tokenizer},weights,config,device:'cpu'});
const out=[];
for(const {text,purpose} of data){
  assert.ok(purpose);
  const ts=performance.now(),p=await DereModel.scan(core,text,purpose);
  assert.notEqual(p.status,'incomplete');
  out.push({ms:performance.now()-ts,found:p.findings.flatMap(r=>r.labels.map(k=>[r.start,r.end,k]))});
}
const archive=sha(await readFile('.cache/browser-check/yandere-'+version+'.zip'));
await writeFile(folder+'results.json',JSON.stringify({archive,version,suite:sha(bytes),device:'WASM CPU',out}));
console.log(version,out.length,'predictions, completed');
