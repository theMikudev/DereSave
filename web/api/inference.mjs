// Private client route. Never reuse this authorization for the public demo.
import {json,bodyOf,service} from '../lib/studio.mjs';
import { timingSafeEqual } from 'node:crypto';
const LIMIT=65536;
function authorized(request){
  const key=process.env.DERE_CLIENT_KEY;
  if(!key||key.length<32||key===process.env.STUDIO_API_KEY)return false;
  const expected=Buffer.from('Bearer '+key);
  const given=Buffer.from(request.headers.get('authorization')||'');
  return expected.length===given.length&&timingSafeEqual(expected,given);
}
async function proxy(request,action){
  if(!authorized(request))return json({error:'unauthorized'},401);
  const cfg=service();
  if(!cfg)return json({error:'studio_not_configured'},503);
  const headers={'X-Studio-Key':cfg.key,'Accept':'application/json'};
  if(cfg.sdk)headers.Authorization='Bearer '+cfg.sdk;
  let body;
  if(action==='scan'){
    if(request.headers.get('content-type')?.split(';')[0].trim().toLowerCase()!=='application/json')return json({error:'expected_json'},415);
    try{
      const data=await bodyOf(request,LIMIT*2+4096);
      if(!data||typeof data.text!=='string'||!data.text.trim()||Object.keys(data).some(k=>!['text','purpose','model'].includes(k))
         ||('purpose' in data&&typeof data.purpose!=='string')
         ||('model' in data&&(typeof data.model!=='string'||!/^[a-z][a-z0-9-]{0,47}$/.test(data.model))))throw SyntaxError();
      if(Buffer.byteLength(data.text)>LIMIT||Buffer.byteLength(data.purpose||'')>2048)throw RangeError();
      headers['Content-Type']='application/json';
      body=JSON.stringify(data);
    }catch(error){return error instanceof RangeError?json({error:'too_large'},413):json({error:'invalid_input'},400)}
  }
  try{
    const result=await fetch(new URL('/v1/'+action,cfg.origin),{
      method:action==='status'?'GET':'POST',headers,body,redirect:'manual',cache:'no-store',
      signal:AbortSignal.timeout(action==='scan'?110000:22000)
    });
    if([401,403].includes(result.status)||(result.status>=300&&result.status<=399))return json({error:'studio_access_required'},502);
    if(!result.headers.get('content-type')?.toLowerCase().startsWith('application/json')){
      return json({error:'studio_not_ready'},503,{'Retry-After':'10'});
    }
    const data=await bodyOf(result,2*1024*1024);
    if(result.status===429||result.status===503){
      return json({error:result.status===429?'busy':data.status==='loading'?'loading':'studio_unavailable'},result.status,{'Retry-After':result.status===429?'3':'10'});
    }
    if(!result.ok){
      const code=({400:'invalid_input',404:'unknown_model',413:'too_large',415:'expected_json'})[result.status];
      return code?json({error:code},result.status):json({error:'studio_error'},502);
    }
    if(!data||typeof data!=='object'||!['review','ok','ready','checking','incomplete','no_model_match'].includes(data.status)){
      return json({error:'unexpected_studio_response'},502);
    }
    const fields=action==='status'?['status','busy','default','model','version','models','loading','update_error']:
      action==='refresh'?['status']:['status','model','version','channel','unit','mode','purpose_source','injection_detected','observations','findings','task','label','scores','embedding'];
    return json(Object.fromEntries(fields.filter(k=>Object.hasOwn(data,k)).map(k=>[k,data[k]])),result.status);
  }catch(error){
    const waiting=error?.name==='TimeoutError'||error?.name==='AbortError';
    return json({error:waiting?'studio_timeout':'studio_unavailable'},waiting?504:502,{'Retry-After':'10'});
  }
}
export function GET(request){return proxy(request,'status')}
export function POST(request){
  return proxy(request,new URL(request.url).searchParams.get('refresh')==='1'?'refresh':'scan');
}
