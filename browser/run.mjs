// Use only built-in Node.js modules. The skill is read after the weights are ready.
import {readFile, mkdir, writeFile, stat, rename, rm} from 'node:fs/promises';
import {homedir} from 'node:os';
import {join} from 'node:path';
import {createHash,randomUUID} from 'node:crypto';
import './compute.js';
import './views.js';
import './model.js';

const local=name=>readFile(new URL('./'+name,import.meta.url));
const sha=bytes=>createHash('sha256').update(bytes).digest('hex');
const cache=join(process.env.XDG_CACHE_HOME||join(homedir(),'.cache'),'deresave');
const flags=process.argv.slice(2);
const offline=flags[0]==='--offline';
if(offline)flags.shift();
async function asset({url,bytes,sha256}){
  if(!/^[a-f0-9]{64}$/.test(sha256)||!url.startsWith('https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/resolve/'))throw Error('Unexpected base artifact');
  const path=join(cache,sha256);
  const cached=await readFile(path).catch(()=>null);
  if(cached?.length===bytes&&sha(cached)===sha256)return cached;
  if(offline)throw Error('Base model absent or damaged. Run once online to initialize the cache.');
  console.error('Loading base artifact from Hugging Face ('+Math.ceil(bytes/1000000)+' MB)');
  const response=await fetch(url,{signal:AbortSignal.timeout(240000),credentials:'omit'});
  if(!response.ok)throw Error('Base artifact unavailable ('+response.status+')');
  const data=new Uint8Array(await response.arrayBuffer());
  if(data.length!==bytes||sha(data)!==sha256)throw Error('Base artifact integrity check failed');
  await mkdir(cache,{recursive:true});
  const tmp=join(cache,randomUUID()+'.tmp');
  try{await writeFile(tmp,data,{flag:'wx',mode:0o600});await rename(tmp,path)}
  finally{await rm(tmp,{force:true})}
  return data;
}
async function run(){
  if(!flags.length||flags.length>2||flags[0]==='--help'){
    console.error('node run.mjs [--offline] SKILL.md [purpose]');
    return;
  }
  if(Number(process.versions.node.split('.')[0])<22)throw Error('Node.js 22 or newer required');
  const info=await stat(flags[0]);
  if(!info.isFile()||info.size>16384||Buffer.byteLength(flags[1]||'')>1024)throw Error('Expected a regular UTF-8 file up to 16 KiB and a purpose up to 1 KiB');
  const config=JSON.parse(await local('config.json')),upstream=JSON.parse(await local('upstream.json'));
  const weights=await local('weights.safetensors');
  if(config.channel!=='public'||sha(weights)!==config.weights)throw Error('Model integrity check failed');
  const [encoder,tokenizer]=await Promise.all([asset(upstream.encoder),asset(upstream.tokenizer)]);
  const core=await DereCompute.create({wasm:await local('inference.wasm'),upstream:{encoder,tokenizer},weights,config,device:'cpu'});
  const bytes=await readFile(flags[0]);
  const text=new TextDecoder('utf-8',{fatal:true,ignoreBOM:true}).decode(bytes);
  if(bytes.length>16384||!text.trim())throw Error('A non-empty UTF-8 document up to 16 KiB is required');
  const output=await DereModel.scan(core,text,flags[1]);
  process.stdout.write(JSON.stringify(output,null,2)+'\n');
}
run().catch(error=>{console.error(error.message);process.exitCode=1});
