import test,{after} from 'node:test';
import assert from 'node:assert/strict';
import {GET,POST} from '../web/api/inference.mjs';
import {randomBytes} from 'node:crypto';
const old=globalThis.fetch;
const client=randomBytes(32).toString('hex'),studio=randomBytes(32).toString('hex');
process.env.STUDIO_API_KEY=studio;
process.env.DERE_CLIENT_KEY=client;
const uri='https://dere.example/api/inference';
const headers={authorization:'Bearer '+client,'content-type':'application/json'};
const post=(body,query='')=>POST(new Request(uri+query,{method:'POST',headers,body:JSON.stringify(body)}));
const status=()=>GET(new Request(uri,{headers}));
after(()=>globalThis.fetch=old);
test('requires a separate client credential and fixed HTTPS origin',async()=>{
  globalThis.fetch=()=>assert.fail();
  delete process.env.STUDIO_URL;
  assert.equal((await GET(new Request(uri))).status,401);
  assert.equal((await GET(new Request(uri,{headers:{authorization:'Bearer '+studio}}))).status,401);
  for(const url of ['', 'http://example.test','https://host.test/login','https://host.test/?token=0']){
    process.env.STUDIO_URL=url;
    assert.equal((await status()).status,503);
  }
  process.env.STUDIO_URL='https://studio.example';
});
test('input validation before forwarding',async()=>{
  for(const val of [{text:''},{text:'ok',extra:1},{text:'ok',purpose:2},{text:'ok',model:'/x'},{text:'ok',model:'Upper'}])assert.equal((await post(val)).status,400);
  assert.equal((await post({text:'ä'.repeat(32769)})).status,413);
});
test('only allowlisted status, refresh and scan are proxied',async()=>{
  const text='📎 Sort notes.';
  const requests=[];
  globalThis.fetch=async(url,params)=>{
    assert.equal(url.origin,'https://studio.example');
    assert.equal(params.headers['X-Studio-Key'],studio);
    assert.equal(params.headers.authorization,undefined);
    assert.equal(params.redirect,'manual');
    requests.push(url.pathname);
    if(url.pathname==='/v1/scan')assert.deepEqual(JSON.parse(params.body),{text,model:'other'});
    return Response.json({status:'ok',model:'other',irrelevant:'ignored'});
  };
  const result=await post({text,model:'other'},'?url=elsewhere');
  assert.match(result.headers.get('cache-control'),/no-store/);
  assert.deepEqual(await result.json(),{status:'ok',model:'other'});
  await status();await post({},'?refresh=1');
  assert.deepEqual(requests,['/v1/scan','/v1/status','/v1/refresh']);
});
test('private studio login and startup do not leak upstream pages or credentials',async()=>{
  for(const [sample,expected] of [[new Response(null,{status:302}),502],[new Response('Wait'),503],[Response.json({status:'loading'},{status:503}),503],[Response.json({detail:studio},{status:401}),502]]){
    globalThis.fetch=async()=>sample;
    const r=await status();assert.equal(r.status,expected);assert.ok(!(await r.text()).includes(studio));
  }
});
test('provider token is only sent to the configured private Studio',async()=>{
  const sdk=randomBytes(32).toString('hex');
  process.env.MODELSCOPE_READ_TOKEN=sdk;
  globalThis.fetch=()=>assert.fail();
  assert.equal((await status()).status,503);
  process.env.STUDIO_URL='https://studio-ninodev-deresave.api-inference.modelscope.ai';
  globalThis.fetch=async (url,params)=>{
    assert.equal(params.headers.Authorization,'Bearer '+sdk);
    assert.equal(params.headers['X-Studio-Key'],studio);
    return Response.json({status:'ready',headers:params.headers});
  };
  assert.deepEqual(await (await status()).json(),{status:'ready'});
  delete process.env.MODELSCOPE_READ_TOKEN;
});
