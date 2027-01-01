// Load only release-pinned, text-independent assets before receiving a document.
'use strict';
importScripts('/downloads.js','/compute.js','/gpu.js','/views.js','/model.js');
let engine,current,active=false;
const progress=data=>postMessage({type:'progress',...data});
function fail(code){throw Object.assign(Error(code),{code})}
async function hash(bytes){
  const sha=await crypto.subtle.digest('SHA-256',bytes);
  return Array.from(new Uint8Array(sha),n=>n.toString(16).padStart(2,'0')).join('');
}
async function load(files,total){
  let loaded=0,store;
  try{store=await caches.open('deresave-model-v1')}catch{/* Private storage can be disabled. */}
  const report=()=>progress({phase:'download',loaded,total,device:'pending'});
  report();
  async function get(file){
    const key=new URL('/model-cache/'+file.sha256,location.origin).href;
    if(store){
      try{
        const cached=await store.match(key);
        if(cached){
          const bytes=new Uint8Array(await cached.arrayBuffer());
          if(bytes.length===file.bytes&&await hash(bytes)===file.sha256){
            loaded+=bytes.length;report();return bytes;
          }
          await store.delete(key);
        }
      }catch{/* Retry the same immutable URL. */}
    }
    const response=await fetch(file.url,{method:'GET',credentials:'omit',cache:'no-store',
      referrerPolicy:'no-referrer',signal:AbortSignal.timeout(300000)});
    if(!response.ok||!response.body)fail('load_failed');
    const data=new Uint8Array(file.bytes),reader=response.body.getReader();
    let offset=0,last=0;
    for(;;){
      const {value,done}=await reader.read();
      if(done)break;
      if(offset+value.length>data.length){await reader.cancel();fail('integrity')}
      data.set(value,offset);offset+=value.length;loaded+=value.length;
      if(performance.now()-last>80){report();last=performance.now()}
    }
    if(offset!==file.bytes||await hash(data)!==file.sha256)fail('integrity');
    report();
    if(store){
      try{await store.put(key,new Response(data,{headers:{'Content-Type':'application/octet-stream'}}))}
      catch{/* Continue without permanent cache when the quota is exhausted. */}
    }
    return data;
  }
  const output={};
  // Keep the peak memory low on mobile during digest and cache writes.
  for(const [name,file] of Object.entries(files))output[name]=await get(file);
  return output;
}
async function unpack(input,entry){
  const dv=new DataView(input.buffer,input.byteOffset,input.byteLength);
  const dec=new TextDecoder('utf-8',{fatal:true});
  let pos=0;
  async function read(name){
    if(dv.getUint32(pos,true)!==0x04034b50)fail('integrity');
    const method=dv.getUint16(pos+8,true),length=dv.getUint32(pos+18,true),raw=dv.getUint32(pos+22,true);
    const n=dv.getUint16(pos+26,true),start=pos+30+n+dv.getUint16(pos+28,true);
    if(dec.decode(input.subarray(pos+30,pos+30+n))!==name||start+length>input.length||raw>96*1024*1024)fail('integrity');
    pos=start+length;
    const bytes=input.subarray(start,pos);
    if(method===0&&length===raw)return bytes;
    if(method!==8)fail('integrity');
    const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('deflate-raw'));
    const output=new Uint8Array(await new Response(stream).arrayBuffer());
    if(output.length!==raw)fail('integrity');
    return output;
  }
  const config=JSON.parse(dec.decode(await read('config.json')));
  if(config.model!==entry.model||config.version!==entry.version||config.channel!=='public'||
    config.format!=='yandere-skill-delta-int8-v1')fail('integrity');
  const weights=await read('weights.safetensors');
  if(await hash(weights)!==config.weights)fail('integrity');
  return {weights,config};
}
async function prepare(entry){
  if(!globalThis.crypto?.subtle||!globalThis.WebAssembly||!globalThis.DecompressionStream)fail('unsupported');
  try{new DecompressionStream('deflate-raw')}catch{fail('unsupported')}
  const {tokenizer,kernel,encoder}=DereSources;
  const assets=await load({kernel,tokenizer,encoder,model:entry},entry.browserBytes);
  progress({phase:'prepare',loaded:entry.browserBytes,total:entry.browserBytes,device:'pending'});
  const data=await unpack(assets.model,entry);
  assets.model=null;
  return DereCompute.create({...data,wasm:assets.kernel,upstream:assets,progress});
}
self.onmessage=async({data})=>{
  if(active)return;
  active=true;
  try{
    if(data.type==='prepare'){
      const entry=DereDownloads.find(f=>f.model===data.model&&f.version===data.version);
      if(!entry||entry.sha256!==data.sha256)fail('unknown_release');
      if(!engine||current!==entry){engine=await prepare(entry);current=entry}
      postMessage({type:'ready',device:engine.device});
    }else if(data.type==='scan'&&engine){
      const result=await DereModel.scan(engine,data.text,data.purpose);
      postMessage({type:'result',result});
    }else fail('local_failed');
  }catch(e){
    const code=['unknown_release','too_large','integrity','unsupported','load_failed'].includes(e?.code)?e.code:
      data.type==='prepare'?'load_failed':'local_failed';
    postMessage({type:'error',code});
  }finally{active=false}
};
