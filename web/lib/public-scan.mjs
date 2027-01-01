// Public model inference. This handler accepts a frozen model+version pair only.
// No arbitrary endpoint, credentials, Studio management or user-chosen model path.
import {createHmac} from 'node:crypto';
import {isIP} from 'node:net';
import {bodyOf,json,service} from './studio.mjs';

const versionPattern=/^(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)$/;
const codePattern=/^[a-z][a-z0-9_]{0,47}$/;
const statusTypes=new Set(['review','no_model_match','incomplete']);
const rangeTypes=new Set(['span','candidate','window']);
const integer=Number.isSafeInteger;
function keyOf(request,key) {
  // At Vercel's edge this value is set by the platform. Ignore user forwarding headers.
  const value=request.headers.get('x-vercel-forwarded-for')?.trim()||'';
  const family=isIP(value);
  let group='shared';
  if(family===4) group=value;
  if(family===6&&!value.includes('%')) {
    const canonical=new URL('http://['+value+']/').hostname.slice(1,-1);
    const [left,right]=canonical.split('::');
    const words=left?left.split(':'):[];
    const end=right?right.split(':'):[];
    while(words.length+end.length<8) words.push('0');
    words.push(...end);
    // Mapped IPv4 must share quotas with its ordinary IPv4 representation.
    if(words.slice(0,5).every(k=>k==='0')&&words[5]==='ffff') {
      group=words.slice(6).flatMap(w=>[parseInt(w,16)>>8,parseInt(w,16)&255]).join('.');
    } else group=words.slice(0,4).join(':')+'/64';
  }
  return createHmac('sha256',key).update('dere-playground-v1\0'+group).digest('hex');
}
function range(item,length){
  const {start,end}=item;
  if(!integer(start)||!integer(end)||start<0||start>=end||end>length)throw RangeError();
  return {start,end};
}
function response(data,entry,text){
  if(data?.channel!=='public'||data.model!==entry.model||data.version!==entry.version||
      data.unit!=='unicode_codepoint'||data.mode!=='skill'||!statusTypes.has(data.status)||
      !['unknown','provided','document'].includes(data.purpose_source)||
      typeof data.injection_detected!=='boolean'||!Array.isArray(data.findings)||
      !Array.isArray(data.observations)||data.findings.length>8192||data.observations.length>2048)throw TypeError();
  const length=Array.from(text).length;
  const findings=data.findings.map(item=>{
    if(!Array.isArray(item.labels)||!item.labels.length||item.labels.length>16||
       !item.labels.every(k=>typeof k==='string'&&codePattern.test(k))||!rangeTypes.has(item.range_type))throw TypeError();
    const out={...range(item,length),labels:item.labels,range_type:item.range_type};
    if(item.context!==undefined){
      if(item.encoding!==undefined||!Array.isArray(item.context)||!item.context.length||item.context.length>3)throw TypeError();
      const roles=new Set();
      out.context=item.context.map(ref=>{
        if(!['object','destination','instruction'].includes(ref.role)||roles.has(ref.role))throw TypeError();
        roles.add(ref.role);
        return {...range(ref,item.start),role:ref.role};
      });
    }
    if(item.encoding!==undefined){
      if(!Array.isArray(item.encoding)||!item.encoding.every(tag=>typeof tag==='string'&&codePattern.test(tag)))throw TypeError();
      const bounds=range({start:item.decoded_start,end:item.decoded_end},262144);
      Object.assign(out,{encoding:item.encoding,decoded_start:bounds.start,decoded_end:bounds.end});
    }
    return out;
  });
  const observations=data.observations.map(item=>{
    if(typeof item.kind!=='string'||!codePattern.test(item.kind)) throw TypeError();
    return {...range(item,length),kind:item.kind};
  });
  if((data.status==='no_model_match'&&findings.length)||(data.status==='review'&&!findings.length))throw TypeError();
  return {model:entry.model,version:entry.version,channel:'public',unit:data.unit,mode:data.mode,
    status:data.status,purpose_source:data.purpose_source,injection_detected:data.injection_detected,findings,observations};
}
function notReady(code='unavailable',status=503,seconds=10){
  return json({error:code},status,{'Retry-After':String(seconds)});
}
function validText(s){return typeof s==='string'&&!/[\ud800-\udfff]/u.test(s);}
export async function scanPublic(request, releases) {
  const url=new URL(request.url);
  const origin=request.headers.get('origin');
  if((origin&&origin!==url.origin)||(request.headers.get('sec-fetch-site')==='cross-site'))return json({error:'origin_denied'},403);
  if(url.search||request.method!=='POST')return json({error:'invalid_input'},400);
  if(request.headers.get('content-type')?.split(';')[0].trim().toLowerCase()!=='application/json')return json({error:'expected_json'},415);
  let input;
  try {
    input=await bodyOf(request,106496);
    if(!input||!validText(input.text)||!input.text.trim()||('purpose' in input&&!validText(input.purpose))||
       !validText(input.model)||!validText(input.version)||
       Object.keys(input).some(k=>!['model','version','text','purpose'].includes(k)))throw TypeError();
    if(Buffer.byteLength(input.text)>16384||Buffer.byteLength(input.purpose||'')>1024)throw RangeError();
  } catch(e) {return e instanceof RangeError?json({error:'too_large'},413):json({error:'invalid_input'},400)}
  const entry=releases.find(r=>r.model===input.model&&r.version===input.version);
  if(!entry||!versionPattern.test(entry.version)||entry.version.length>60||
      !/^[a-z][a-z0-9-]{0,47}$/.test(entry.model)||!/^[a-f0-9]{64}$/.test(entry.fingerprint))
    return json({error:'unknown_release'},404);
  const cfg=service();
  if(!cfg) return notReady();
  try{
    const headers={'X-Studio-Key':cfg.key,'X-Release-Wait':'1','Content-Type':'application/json','Accept':'application/json'};
    if(cfg.sdk)headers.Authorization='Bearer '+cfg.sdk;
    const result=await fetch(new URL('/v1/playground',cfg.origin),{
      method:'POST',headers,body:JSON.stringify({model:entry.model,version:entry.version,
        fingerprint:entry.fingerprint,client:keyOf(request,cfg.key),text:input.text,purpose:input.purpose||''}),
      redirect:'manual',cache:'no-store',signal:AbortSignal.timeout(110000)
    });
    if(!result.headers.get('content-type')?.toLowerCase().startsWith('application/json'))return notReady();
    const data=await bodyOf(result,2*1024*1024);
    if([429,503].includes(result.status)){
      const delay=parseInt(result.headers.get('Retry-After')||'',10);
      const error=result.status===429?(data?.error==='rate_limited'?'rate_limited':'busy'):
          data?.status==='loading'?'loading':'unavailable';
      return notReady(error,result.status,Number.isFinite(delay)?Math.max(1,Math.min(3600,delay)):10);
    }
    if([400,413].includes(result.status))return json({error:result.status===400?'invalid_input':'too_large'},result.status);
    if(result.status!==200)return notReady('unavailable',502);
    return json(response(data,entry,input.text));
  }catch(e){return ['AbortError','TimeoutError'].includes(e?.name)?notReady('timeout',504):notReady('unavailable',502)}
}
