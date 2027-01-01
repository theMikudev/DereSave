"""CPU Playground. One worker, shared quota across Vercel instances.
The API receives keyed address digests, never browser IPs. No request text is persisted.
"""
from collections import deque,OrderedDict
from pathlib import Path
import math,re,asyncio,time,tempfile,json,hmac,threading
from storage import IDENTIFIER,channel_for,validate,verify_bucket,fingerprint,prepare,load_snapshot
CLIENT=re.compile(r'[a-f0-9]{64}')
MODEL_LOCK=threading.Lock()

class Budget:
    """Single event loop, sliding windows. Only admissions occupy a slot."""
    def __init__(self):
        self.events=deque()
    def admit(self,client,now=None):
        now=time.monotonic() if now is None else now
        while self.events and self.events[0][0]<=now-3600:self.events.popleft()
        blocked=0
        for period,total,own in ((60,12,3),(3600,180,20)):
            group=[when for when,key in self.events if when>now-period]
            local=[when for when,key in self.events if when>now-period and key==client]
            for times,limit in ((group,total),(local,own)):
                if len(times)>=limit:blocked=max(blocked,math.ceil(times[-limit]+period-now))
        if not blocked:self.events.append((now,client))
        return blocked

def validate_request(obj):
    if not isinstance(obj,dict) or set(obj)!={'text','purpose','model','version','fingerprint','client'}:
        raise ValueError('Unexpected fields')
    if not all(isinstance(s,str) for s in obj.values()):raise ValueError('Bad types')
    if not IDENTIFIER.fullmatch(obj['model']) or len(obj['version'])>60 or channel_for(obj['version'])!='public':
        raise ValueError('Unknown model')
    if not CLIENT.fullmatch(obj['client']) or not CLIENT.fullmatch(obj['fingerprint']):
        raise ValueError('Invalid request metadata')
    if not obj['text'].strip():raise ValueError('Empty')
    if len(obj['text'].encode())>16384 or len(obj['purpose'].encode())>1024:raise OverflowError()

def load_archive(source,cache,name,version,expected):
    api,bucket=source()
    verify_bucket(api,bucket)
    with tempfile.TemporaryDirectory() as tmp:
        f=Path(tmp)/'model.json'
        api.download_bucket_files(bucket,[(f'deresave/models/{name}/{version}.json',f)],raise_on_missing_files=True)
        if f.stat().st_size>131072:raise ValueError('Manifest size')
        item=json.loads(f.read_bytes())
        validate(item)
        if item['version']!=version or not hmac.compare_digest(fingerprint(item),expected):
            raise ValueError('Unverified manifest')
        if (item['runtime']=='yandere-v1')!=(name=='yandere'):raise ValueError('Incompatible runtime')
    with MODEL_LOCK:
        folder=prepare(api,bucket,cache,item)
        return load_snapshot(folder,name,item)

class Playground:
    def __init__(self):
        self.cache=OrderedDict()
        self.quota=Budget()
        self.loading=None
        self.backoff={}
    def resolve(self,source,cache,runtime,obj):
        key=(obj['model'],obj['version'],obj['fingerprint'])
        # A verified release can also be the active default. An internal model never qualifies.
        if runtime.name==key[0] and runtime.identity==key[2] and runtime.model and runtime.model.cfg['version']==key[1]:
            return runtime.model
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        if self.backoff.get(key,0)>time.monotonic():raise ValueError('Retry later')
        if self.loading is None or self.loading.done():
            self.loading=asyncio.create_task(self.load(source,cache,key))
        return None
    async def load(self,source,cache,key):
        try:
            model=await asyncio.to_thread(load_archive,source,cache,*key)
            self.cache[key]=model
            self.backoff.pop(key,None)
            while len(self.cache)>2:self.cache.popitem(last=False)
        except Exception as exc:
            self.backoff[key]=time.monotonic()+30
            print('Playground update failed:',type(exc).__name__,flush=True)
