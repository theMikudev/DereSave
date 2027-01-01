"""Private, CPU-only service. Never execute submitted text or log prompts."""
import asyncio, hmac, json, os, time
from pathlib import Path
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from playground import Playground,MODEL_LOCK,validate_request
from fastapi.responses import JSONResponse
from storage import IDENTIFIER, fingerprint, read_registry, prepare, load_snapshot
os.environ.update(CUDA_VISIBLE_DEVICES='-1',YANDERE_SERVING='1',HF_HUB_OFFLINE='0')
os.environ.setdefault('YANDERE_THREADS','2')
CACHE=Path(os.environ.get('YANDERE_CACHE','/tmp/deresave-models'))
LIMIT=65536
def reply(data,status=200,**headers):
    return JSONResponse(data,status_code=status,headers={'Cache-Control':'private, no-store',**headers})
def authorized(request):
    key=os.environ.get('STUDIO_API_KEY','')
    received=request.headers.get('x-studio-key','')
    return len(key)>=32 and hmac.compare_digest(received.encode(),key.encode())
def source():
    from huggingface_hub import HfApi
    token=os.environ.get('HF_TOKEN','')
    bucket=os.environ.get('HF_BUCKET_ID','').strip()
    if not token or not bucket or len(os.environ.get('STUDIO_API_KEY',''))<32:
        raise ValueError('Missing runtime configuration')
    return HfApi(endpoint='https://huggingface.co',token=token),bucket

def load_model(name,record):
    api,bucket=source()
    with MODEL_LOCK:
        folder=prepare(api,bucket,CACHE,record)
        return load_snapshot(folder,name,record)

class Runtime:
    def __init__(self):
        self.catalog=None
        self.model=None
        self.identity=None
        self.name=None
        self.refresh=None
        self.next_check=0
        self.error=None
        self.busy=False
        self.pending=None
    def check(self,name=None,force=False):
        if self.refresh and not self.refresh.done():return
        due=time.monotonic()>=self.next_check or force
        change=name and name!=self.name and self.catalog and name in self.catalog['models']
        if due or change:
            self.pending=name or self.name
            self.refresh=asyncio.create_task(self.update(name,due))
    async def update(self,name,due):
        try:
            if due or not self.catalog:
                self.catalog=await asyncio.to_thread(lambda:read_registry(*source()))
                self.next_check=time.monotonic()+300
            records=self.catalog['models']
            chosen=name if name in records else self.name if self.name in records else self.catalog['default']
            self.pending=chosen
            identity=fingerprint(records[chosen])
            if chosen!=self.name or identity!=self.identity:
                model=await asyncio.to_thread(load_model,chosen,records[chosen])
                # Active scans hold their own reference. Only switch after a complete warm-up.
                self.model,self.name,self.identity=model,chosen,identity
            self.error=None
        except Exception as exc:
            self.error=type(exc).__name__
            self.next_check=time.monotonic()+30
            print('Model update failed:',self.error,flush=True)
        finally:self.pending=None
    def state(self):
        if self.model:return 'ready'
        return 'unavailable' if self.error else 'loading'
runtime=Runtime()
play=Playground()
@asynccontextmanager
async def lifespan(app):
    runtime.check()
    yield
    for task in (runtime.refresh,play.loading):
        if task and not task.done():task.cancel()
app=FastAPI(lifespan=lifespan,docs_url=None,redoc_url=None,openapi_url=None)
@app.get('/')
def root():
    return reply({'service':'DereSave ai','status':'online'})
@app.get('/v1/status')
async def status(request:Request):
    if not authorized(request):return reply({'error':'unauthorized'},401)
    runtime.check()
    response={'status':runtime.state(),'busy':runtime.busy}
    if runtime.model:response.update(model=runtime.name,version=runtime.model.cfg['version'])
    if runtime.catalog:
        response.update(default=runtime.catalog['default'],models={name:r['version'] for name,r in runtime.catalog['models'].items()})
    if runtime.pending:response['loading']=runtime.pending
    if runtime.error:response['update_error']=runtime.error
    return reply(response,200 if runtime.model else 503,**{'Retry-After':'10'})
@app.post('/v1/refresh')
async def refresh(request:Request):
    if not authorized(request):return reply({'error':'unauthorized'},401)
    runtime.check(force=True)
    return reply({'status':'checking'},202)
@app.post('/v1/scan')
async def scan(request:Request):
    if not authorized(request):return reply({'error':'unauthorized'},401)
    if request.headers.get('content-type','').split(';')[0].strip().lower()!='application/json':
        return reply({'error':'expected_json'},415)
    if runtime.busy:return reply({'error':'busy'},429,**{'Retry-After':'3'})
    buf=bytearray()
    async for chunk in request.stream():
        if len(buf)+len(chunk)>LIMIT*2+4096:return reply({'error':'too_large'},413)
        buf.extend(chunk)
    try:
        body=json.loads(buf.decode('utf8'))
        if not isinstance(body,dict) or set(body)-{'text','purpose','model'}:raise ValueError()
        name=body.get('model')
        if 'model' in body and (not isinstance(name,str) or not IDENTIFIER.fullmatch(name)):raise ValueError()
        text,purpose=body.get('text'),body.get('purpose','')
        if not isinstance(text,str) or not text.strip() or not isinstance(purpose,str):raise ValueError()
        if len(text.encode())>LIMIT or len(purpose.encode())>2048:return reply({'error':'too_large'},413)
    except (ValueError,TypeError,RecursionError):
        return reply({'error':'invalid_input'},400)
    if runtime.busy:return reply({'error':'busy'},429,**{'Retry-After':'3'})
    runtime.check(name)
    if runtime.catalog:
        name=name or runtime.catalog['default']
        if name not in runtime.catalog['models']:return reply({'error':'unknown_model'},404)
        if runtime.name!=name:runtime.check(name)
    if not runtime.model or runtime.name!=name:
        return reply({'status':'unavailable' if runtime.error else 'loading'},503,**{'Retry-After':'10'})
    runtime.busy=True
    job=asyncio.create_task(asyncio.to_thread(runtime.model.scan,text,purpose))
    job.add_done_callback(lambda task:setattr(runtime,'busy',False))
    try:
        response=await asyncio.shield(job)
        return reply(response)
    except ValueError:
        return reply({'error':'invalid_input'},400)
    except Exception:
        return reply({'error':'inference_failed'},503)

@app.post('/v1/playground')
async def playground(request:Request):
    if not authorized(request):return reply({'error':'unauthorized'},401)
    if request.headers.get('content-type','').split(';')[0].strip().lower()!='application/json':
        return reply({'error':'expected_json'},415)
    buf=bytearray()
    async for chunk in request.stream():
        if len(buf)+len(chunk)>106496:return reply({'error':'too_large'},413)
        buf.extend(chunk)
    try:
        body=json.loads(buf.decode('utf8'))
        validate_request(body)
    except OverflowError:return reply({'error':'too_large'},413)
    except (ValueError,TypeError,RecursionError):return reply({'error':'invalid_input'},400)
    if runtime.busy:return reply({'error':'busy'},429,**{'Retry-After':'4'})
    try:
        model=play.resolve(source,CACHE,runtime,body)
    except ValueError:return reply({'status':'unavailable'},503,**{'Retry-After':'30'})
    if model is None and request.headers.get('x-release-wait')=='1' and play.loading is not None:
        # Keep a first user-initiated request alive through a cold version switch.
        # Do not retry an inference or consume two quota slots for one click.
        pending=play.loading
        try:
            await asyncio.wait_for(asyncio.shield(pending),timeout=55)
            model=play.resolve(source,CACHE,runtime,body)
        except asyncio.TimeoutError:pass
        except ValueError:return reply({'status':'unavailable'},503,**{'Retry-After':'30'})
    if model is None:return reply({'status':'loading'},503,**{'Retry-After':'10'})
    if runtime.busy:return reply({'error':'busy'},429,**{'Retry-After':'4'})
    wait=play.quota.admit(body['client'])
    if wait:return reply({'error':'rate_limited'},429,**{'Retry-After':str(wait)})
    runtime.busy=True
    job=asyncio.create_task(asyncio.to_thread(model.scan,body['text'],body['purpose']))
    job.add_done_callback(lambda task:setattr(runtime,'busy',False))
    try:
        result=await asyncio.shield(job)
        if result.get('model')!=body['model'] or result.get('version')!=body['version'] or result.get('channel')!='public':
            raise RuntimeError('Model identity changed')
        return reply(result)
    except ValueError:return reply({'error':'invalid_input'},400)
    except Exception:return reply({'error':'inference_failed'},503)
