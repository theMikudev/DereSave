import test,{after,beforeEach} from 'node:test';
import assert from 'node:assert/strict';
import {randomBytes} from 'node:crypto';
import {scanPublic} from '../web/lib/public-scan.mjs';
import {GET,POST} from '../web/api/playground.mjs';
import {released} from '../web/lib/released.mjs';
import '../web/playground.js';

const secret=()=>randomBytes(32).toString('hex');
const original=globalThis.fetch;
const url='https://demo.example/api/playground';
const headers={'content-type':'application/json','x-vercel-forwarded-for':'192.0.2.6'};
const current={model:'yandere',version:'1.2.1',fingerprint:secret()};
const prior={...current,version:'1.2.0',fingerprint:secret()};
const payload={text:'📄 Check notes.',purpose:'Sort notes',model:current.model,version:current.version};
const result={model:current.model,version:current.version,unit:'unicode_codepoint',purpose_source:'provided',
  injection_detected:false,status:'review',mode:'skill',channel:'public',
  findings:[{start:2,end:7,labels:['out_of_scope'],range_type:'span'}],observations:[]};
process.env.STUDIO_API_KEY=secret();
process.env.STUDIO_URL='https://studio.example';
delete process.env.MODELSCOPE_READ_TOKEN;
const req=(value=payload,h={},query='')=>new Request(url+query,{method:'POST',headers:{...headers,...h},body:JSON.stringify(value)});
const call=(v=payload,h={},q='')=>scanPublic(req(v,h,q),[prior,current]);
beforeEach(()=>{globalThis.fetch=()=>assert.fail('Unexpected upstream request')});
after(()=>{globalThis.fetch=original});
test('only approved stable releases are visible to the proxy',async()=>{
  for (const r of released) {
    assert.match(r.version,/^\d+\.\d+\.\d+$/);
    assert.match(r.fingerprint,/^[a-f0-9]{64}$/);
  }
  assert.equal(GET().status,405);
  assert.equal((await POST(req({...payload,version:'1.2.1-alpha.1'}))).status,404);
  assert.equal((await scanPublic(req(),[])).status,404);
  for(const v of ['1.2.1-alpha.1','1.2.1-rc.3','1.2.1+local','01.1.1','../x']){
    assert.equal((await scanPublic(req({...payload,version:v}),[{...current,version:v}])).status,404);
  }
  assert.equal((await call({...payload,model:'other'})).status,404);
  assert.equal((await call({...payload,version:'1.2.2'})).status,404);
});
test('input, byte limits, origin, no management or client overrides',async()=>{
  for (const value of [null,{},'x',{...payload,text:'   '},{...payload,text:'\ud800'},{...payload,purpose:null},
    {...payload,channel:'internal'},{...payload,fingerprint:secret()},{...payload,client:'1'}])assert.equal((await call(value)).status,400);
  assert.equal((await call({...payload,text:'x'.repeat(16385)})).status,413);
  assert.equal((await call({...payload,purpose:'ä'.repeat(513)})).status,413);
  assert.equal((await call(payload,{'content-type':'text/plain'})).status,415);
  assert.equal((await call(payload,{origin:'https://other.example'})).status,403);
  assert.equal((await call(payload,{'sec-fetch-site':'cross-site'})).status,403);
  assert.equal((await call(payload,{},'?refresh=1')).status,400);
});
test('verified archive for each version, no upstream diagnostics or client credential exposure',async()=>{
  const keys=[];
  globalThis.fetch=async (target,init)=>{
    assert.equal(target.href,'https://studio.example/v1/playground');
    assert.equal(init.redirect,'manual');
    assert.equal(init.headers['X-Release-Wait'],'1');
    assert.equal(init.headers['X-Studio-Key'],process.env.STUDIO_API_KEY);
    assert.ok(!init.headers.Authorization);
    const v=JSON.parse(init.body);
    assert.equal(v.fingerprint,v.version===current.version?current.fingerprint:prior.fingerprint);
    assert.match(v.client,/^[0-9a-f]{64}$/);
    assert.equal(v.text,payload.text);
    keys.push(v.client);
    return Response.json({...result,version:v.version,private:secret(),findings:[{...result.findings[0],debug:secret()}]});
  };
  const out=await call(payload,{origin:'https://demo.example','x-forwarded-for':'198.51.100.1',authorization:'ignored'});
  assert.match(out.headers.get('cache-control'),/no-store/);
  assert.deepEqual(await out.json(),result);
  assert.equal((await (await call({...payload,version:prior.version})).json()).version,prior.version);
  for (const v of ['::ffff:192.0.2.6','2001:db8:0:1::1','2001:db8:0:1::5','2001:db8:0:2::7']){
    assert.equal((await call(payload,{'x-vercel-forwarded-for':v})).status,200);
  }
  assert.equal(keys[0],keys[1]);assert.equal(keys[1],keys[2]);
  assert.equal(keys[3],keys[4]);assert.notEqual(keys[4],keys[5]);assert.notEqual(keys[0],keys[3]);
});
test('fail closed on any mismatch, invalid offsets or upstream errors',async()=>{
  for(const more of [{channel:'internal'},{version:'1.2.0'},{model:'other'},{status:'no_model_match'},
                    {findings:[{...result.findings[0],end:payload.text.length}]},{observations:[{start:3,end:1,kind:'letters'}]}]){
    globalThis.fetch=async()=>Response.json({...result,...more});
    const v=await call();assert.equal(v.status,502);assert.deepEqual(await v.json(),{error:'unavailable'});
  }
  globalThis.fetch=async()=>new Response('private',{status:302,headers:{location:'https://elsewhere.example'}});
  assert.equal((await call()).status,503);
  globalThis.fetch=async()=>Response.json({error:'rate_limited',detail:'private'},{status:429,headers:{'retry-after':'32'}});
  const rate=await call();assert.equal(rate.status,429);assert.equal(rate.headers.get('retry-after'),'32');
  assert.deepEqual(await rate.json(),{error:'rate_limited'});
});
test('local worker receives only release metadata before it is ready, then a Unicode document, with cancellation',async()=>{
  const messages=[];
  let terminated=0,mode='ok';
  const originalWorker=globalThis.Worker;
  globalThis.DereDownloads=[{...current,sha256:secret()}];
  globalThis.Worker=class {
    constructor(url){assert.equal(url,'/scan-worker.js')}
    postMessage(data){
      messages.push(data);
      queueMicrotask(()=>{
        if(mode==='pending')return;
        if(mode==='integrity')this.onmessage({data:{type:'error',code:'integrity'}});
        else if(data.type==='prepare')this.onmessage({data:{type:'ready',device:'cpu'}});
        else this.onmessage({data:{type:'result',result:{...result,device:'cpu'}}});
      });
    }
    terminate(){terminated++}
  };
  try{
    assert.equal(DerePlayground.local,true);
    assert.deepEqual(await DerePlayground.scan(payload),{...result,device:'cpu'});
    assert.deepEqual(Object.keys(messages[0]).sort(),['model','sha256','type','version']);
    assert.deepEqual(messages[1],{type:'scan',text:payload.text,purpose:payload.purpose});
    await assert.rejects(DerePlayground.scan({...payload,text:'🙂'.repeat(4097)}),e=>e.code==='too_large');
    await assert.rejects(DerePlayground.scan({...payload,version:'0.0.0'}),e=>e.code==='unknown_release');
    assert.equal(messages.length,2);
    mode='integrity';
    await assert.rejects(DerePlayground.scan(payload),e=>e.code==='integrity');
    assert.equal(messages.length,3);assert.equal(terminated,1);
    mode='pending';
    const c=new AbortController();
    const promise=DerePlayground.scan({...payload,signal:c.signal});
    c.abort();
    await assert.rejects(promise,e=>e.name==='AbortError');
    await assert.rejects(DerePlayground.scan({...payload,signal:c.signal}),e=>e.name==='AbortError');
    assert.equal(terminated,2);
  }finally{globalThis.Worker=originalWorker;delete globalThis.DereDownloads}
});
test('back references carry role and earlier Unicode ranges only',async()=>{
  const send=refs=>{
    const verdict={...result,findings:[{start:8,end:13,labels:['data_disclosure'],range_type:'candidate',context:refs}]};
    globalThis.fetch=async()=>Response.json(verdict);
    return call();
  };
  const entry={start:2,end:7,role:'destination'};
  const ok=await send([{...entry,ignored:'do not echo'}]);
  assert.equal(ok.status,200);
  assert.deepEqual((await ok.json()).findings[0].context,[entry]);
  for(const refs of [[{...entry,end:9}],[entry,entry],[{...entry,role:'unknown'}],[],[null]]){
    assert.equal((await send(refs)).status,502);
  }
});
