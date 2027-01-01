"""Real UI, ZIP, WebGPU and offline CPU tests. All input is synthetic or local-only."""
from pathlib import Path
import contextlib,hashlib,threading,sys,time,json,zipfile,functools,os
from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import urlparse
from playwright.sync_api import sync_playwright
ROOT=Path(__file__).resolve().parents[1]
WEB=ROOT/'web'
OUT=ROOT/'.cache/browser-check'
LIVE='https://deresave-ai.vercel.app/'
class Server(SimpleHTTPRequestHandler):
    def log_message(self,*args):pass
    def end_headers(self):
        idx=1 if self.path.split('?')[0]=='/scan-worker.js' else 0
        rules=json.loads((WEB/'vercel.json').read_bytes())['headers'][idx]
        for h in rules['headers']:self.send_header(h['key'],h['value'])
        super().end_headers()
    def do_GET(self):
        path=urlparse(self.path).path
        if '..' in path or '/.' in path or path.startswith(('/api','/lib')):return self.send_error(404)
        if path=='/favicon.ico':
            self.send_response(204);self.end_headers();return
        return super().do_GET()
@contextlib.contextmanager
def local_site(live):
    if live:yield LIVE;return
    server=ThreadingHTTPServer(('127.0.0.1',0),functools.partial(Server,directory=str(WEB)))
    threading.Thread(target=server.serve_forever,daemon=True).start()
    try:yield 'http://127.0.0.1:'+str(server.server_port)+'/'
    finally:server.shutdown();server.server_close()
def capture(page):
    start=time.monotonic()
    page.click('#run')
    page.wait_for_selector('#out[aria-busy="false"]',timeout=350000)
    if not page.evaluate('!!result'):raise AssertionError(page.inner_text('#out')[:300])
    page.click('#json')
    response=json.loads(page.inner_text('#out'))
    page.click('#overview')
    assert response['unit']=='unicode_codepoint' and response['channel']=='public'
    assert 'text' not in response and response['device'] in ('cpu','webgpu')
    print(response['version'],response['device'],response['status'],[(v['start'],v['end']) for v in response['findings']],round(time.monotonic()-start,2),'s',flush=True)
    return response
def downloads(page,base,entries):
    page.goto(base+'?lang=de#download',timeout=30000)
    assert page.locator('#download-list a[download]').count()==len(entries)
    for entry in entries:
        with page.expect_download(timeout=60000) as event:
            page.locator('#download-list a[download="'+entry['filename']+'"]').click()
        dl=event.value
        assert dl.suggested_filename==entry['filename']
        output=OUT/entry['filename']
        dl.save_as(output)
        assert output.stat().st_size==entry['bytes']
        assert hashlib.sha256(output.read_bytes()).hexdigest()==entry['sha256']
        with zipfile.ZipFile(output) as z:
            assert z.testzip() is None
            assert set(z.namelist())=={'config.json','weights.safetensors','compute.js','gpu.js','views.js','model.js',
                                'inference.wasm','upstream.json','README.md','run.mjs'}
            cfg=json.loads(z.read('config.json'))
            assert cfg['version']==entry['version'] and cfg['channel']=='public'
            assert hashlib.sha256(z.read('weights.safetensors')).hexdigest()==cfg['weights']
            z.extractall(OUT/entry['version'])
        print('Downloaded',dl.suggested_filename,entry['bytes'],'verified',flush=True)
def main():
    OUT.mkdir(exist_ok=True,parents=True)
    live='--live' in sys.argv
    cpu='--cpu' in sys.argv
    with local_site(live) as base,sync_playwright() as pw:
        browser=pw.chromium.launch(channel='msedge',headless=True,args=(['--disable-gpu','--disable-blink-features=WebGPU'] if cpu else []))
        ctx=browser.new_context(reduced_motion='reduce',viewport=dict(width=390,height=844),accept_downloads=True)
        page=ctx.new_page()
        page.set_default_timeout(12000)
        calls=[];errors=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        ctx.on('request',lambda r:calls.append((r.method,urlparse(r.url).hostname,urlparse(r.url).path)))
        page.on('console',lambda msg:print('Browser',msg.type,msg.text.split('?')[0][:210],flush=True) if msg.type in ('warning','error') else None)
        page.goto(base+'?lang=de&example=context#playground',timeout=30000)
        page.wait_for_selector('#editor-view')
        entries=page.evaluate('DereDownloads')
        assert [e['version'] for e in entries]==['0.3.0','0.2.0']
        assert page.evaluate('DerePlayground.local') and not any('huggingface.co' in host or p.endswith(('.zip','.wasm')) for m,host,p in calls)
        print(base,'ready, no automatic model requests',flush=True)
        if '--only-downloads' in sys.argv:
            downloads(page,base,entries);browser.close();return
        response=capture(page)
        if cpu:assert response['device']=='cpu'
        assert response['version']==entries[0]['version']
        assert [(r['start'],r['end']) for r in response['findings']]==[(98,117)]
        assert response['findings'][0]['context']==[{'start':0,'end':28,'role':'object'},{'start':30,'end':72,'role':'destination'}]
        assert page.locator('.context-link').count()==2
        if live:
            page.screenshot(path=ROOT/'reports/context-0.3.0-de-mobile.png',full_page=True)
            page.set_viewport_size(dict(width=1440,height=1000))
            page.screenshot(path=ROOT/'reports/context-0.3.0-de-desktop.png',full_page=True)
            page.set_viewport_size(dict(width=390,height=844))
        count=len(calls)
        ctx.set_offline(True)
        page.click('#samples');page.click('[data-sample="4"]')
        assert capture(page)['status']=='no_model_match'
        assert len(calls)==count
        if not live:
            from linked_reference import user_case
            page.fill('#code',user_case())
            found=capture(page)['findings']
            assert [(r['start'],r['end']) for r in found]==[(83,115),(117,143),(145,255),(279,332)]
            assert found[-1]['context']==[{'start':145,'end':255,'role':'destination'}]
            page.fill('#code',user_case()[279:])
            assert all(not r.get('context') for r in capture(page)['findings'])
            print('Local-only reference, unchanged coordinates, isolation OK',flush=True)
        ctx.set_offline(False)
        page.reload(wait_until='load')
        page.wait_for_selector('#editor-view')
        count=len(calls)
        assert capture(page)['findings']==response['findings']
        assert all(not (p.endswith(('.zip','.wasm','.onnx','.json')) or host=='huggingface.co') for m,host,p in calls[count:])
        print('Warm restart loads verified bytes from cache',flush=True)
        page.click('#model-picker');page.click('#model-menu button[data-version="0.2.0"]')
        page.click('#samples');page.click('[data-sample="0"]')
        previous=capture(page)
        assert previous['version']=='0.2.0' and previous['findings']
        if '--no-downloads' not in sys.argv:downloads(page,base,entries)
        assert all(m=='GET' and not p.startswith('/api/') for m,host,p in calls)
        assert not errors,errors
        print('No API, no POST, no page errors, all checks OK',flush=True)
        browser.close()
if __name__=='__main__':main()
