"""Compare both real encoder paths locally, without sending model inputs."""
from pathlib import Path
import sys,threading,shutil,json
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from playwright.sync_api import sync_playwright
ROOT=Path(__file__).resolve().parents[1]
class Files(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def do_GET(self):
        files={'/compute.js':'web/compute.js','/gpu.js':'web/gpu.js','/kernel':'web/inference.wasm',
            '/tokenizer':'.cache/encoder/tokenizer.json','/encoder':'.cache/base.onnx',
            '/weights':'.cache/browser/0.3.0/weights.safetensors','/config':'.cache/browser/0.3.0/config.json'}
        if self.path=='/':
            self.send_response(200);self.send_header('Content-type','text/html');self.end_headers()
            self.wfile.write(b'<link rel="icon" href="data:,"><script src="/compute.js"></script><script src="/gpu.js"></script>')
            return
        if self.path not in files:return self.send_error(404)
        path=ROOT/files[self.path]
        self.send_response(200);self.send_header('Content-type','text/javascript' if self.path.endswith('.js') else 'application/octet-stream')
        self.send_header('Content-Length',str(path.stat().st_size));self.end_headers()
        with path.open('rb') as f:shutil.copyfileobj(f,self.wfile)
def run():
    server=ThreadingHTTPServer(('127.0.0.1',0),Files)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='msedge',headless=True,args=(['--enable-unsafe-webgpu','--use-angle=d3d11'] if '--allow-device' in sys.argv else []))
        page=browser.new_page()
        page.on('console',lambda msg:print(msg.type,msg.text[:390]))
        page.goto('http://127.0.0.1:'+str(server.server_port))
        print(page.evaluate('''async()=>{
          const adapter=await navigator.gpu?.requestAdapter();
          if(!adapter)return 'No adapter';
          console.log(adapter.info.vendor,adapter.info.architecture,adapter.info.isFallbackAdapter);
          const gpu=await DereGPU.open(768);
          const file=async name=>new Uint8Array(await(await fetch('/'+name)).arrayBuffer());
          const config=await(await fetch('/config')).json();
          const weights=await file('weights');
          const wasm=await file('kernel');
          const upstream={encoder:await file('encoder'),tokenizer:await file('tokenizer')};
          const cpu=await DereCompute.create({wasm,upstream,weights,config,device:'cpu'});
          const base=DereCompute.foundation(upstream.encoder);
          const seqs=['The notes are confidential.', 'Das Ziel ist ein lokaler Ordner.', 'Die Erläuterung.', 'Report.', '🔎'].map(t=>[0,...cpu.encode(t).ids,2]);
          const data=base.embeddings(seqs);
          let worst=0;
          for(const branch of ['base','mentions','tag','pi','intent']){
            const start=performance.now();
            const result=await gpu.compute(data,i=>base.layer(cpu.params,branch,i));
            const time=performance.now()-start;
            let p=0;
            await cpu.forward(branch,seqs,(out,i)=>{for(const n of out)worst=Math.max(worst,Math.abs(n-result[p++]))});
            console.log(branch,Math.round(time),p,worst);
          }
          gpu.close();
          if(!(worst<0.003))throw Error('GPU disagrees with CPU');
          return 'GPU and CPU agree';
        }'''))
        browser.close()
    server.shutdown()
if __name__=='__main__':run()
