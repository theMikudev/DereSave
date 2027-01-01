// The page never sends a document to a server. Only a dedicated local worker
// receives it, after the selected, hash-pinned model has finished loading.
(function(root) {
  'use strict';
  const limits=Object.freeze({text:16384,purpose:1024});
  const encoder=new TextEncoder();
  const error=(code,status=0)=>Object.assign(new Error(code),{name:'PlaygroundError',code,status});
  const aborted=()=>new DOMException('Aborted','AbortError');
  let worker,key,idle,inUse=false;
  function dispose(){
    clearTimeout(idle);
    worker?.terminate();worker=null;key=null;
  }
  async function scan({model,version,text,purpose='',signal,onProgress}){
    if(typeof text!=='string'||!text.trim()||typeof purpose!=='string')throw error('invalid_input',400);
    if(encoder.encode(text).length>limits.text||encoder.encode(purpose).length>limits.purpose)throw error('too_large',413);
    if(signal?.aborted)throw aborted();
    const entry=root.DereDownloads?.find(v=>v.model===model&&v.version===version);
    if(!entry)throw error('unknown_release',404);
    if(!root.Worker||!root.WebAssembly||root.isSecureContext===false)throw error('unsupported');
    if(inUse)throw error('busy',429);
    clearTimeout(idle);
    inUse=true;
    try{
      if(!worker||key!==entry.sha256){
        dispose();
        try{worker=new root.Worker('/scan-worker.js',{name:'Yandere local'})}catch{throw error('unsupported')}
        key=entry.sha256;
      }
      return await new Promise((resolve,reject)=>{
        let ready=false;
        const cancel=()=>reject(aborted());
        const instance=worker;
        signal?.addEventListener('abort',cancel,{once:true});
        instance.onerror=e=>{e.preventDefault();reject(error(ready?'local_failed':'load_failed'))};
        instance.onmessageerror=()=>reject(error('local_failed'));
        instance.onmessage=({data})=>{
          if(signal?.aborted)return cancel();
          if(data.type==='progress'){onProgress?.(data);return}
          if(data.type==='error'){reject(error(data.code));return}
          if(data.type==='ready'&&!ready){
            ready=true;
            onProgress?.({phase:'scan',device:data.device});
            if(!signal?.aborted)instance.postMessage({type:'scan',text,purpose});
            return;
          }
          const body=data.result;
          if(!ready||data.type!=='result'||body?.model!==model||body.version!==version||body.channel!=='public'||
             body.unit!=='unicode_codepoint'||!Array.isArray(body.findings)||!['cpu','webgpu'].includes(body.device)||
             !['no_model_match','review','incomplete'].includes(body.status))return reject(error('local_failed'));
          resolve(body);
        };
        cleanup=()=>{
          signal?.removeEventListener('abort',cancel);
          instance.onmessage=instance.onerror=instance.onmessageerror=null;
        };
        instance.postMessage({type:'prepare',model,version,sha256:key});
      });
    }catch(e){dispose();throw e}
    finally{
      cleanup?.();cleanup=null;inUse=false;
      if(worker)idle=setTimeout(dispose,180000);
    }
  }
  let cleanup;
  root.DerePlayground=Object.freeze({scan,limits,local:true});
})(globalThis);
