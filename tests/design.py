"""Responsive visual checks. Releases and inference are mocked locally on request.
Never contacts the production API or sends text off this machine.
"""
from pathlib import Path
import argparse, json, os, sys
from urllib.parse import urlparse
from playwright.sync_api import sync_playwright
ROOT=Path(__file__).resolve().parents[1]
WEB=ROOT/'web'
OUT=ROOT/'.cache'
BASE='http://localhost/'
parser=argparse.ArgumentParser()
parser.add_argument('views',nargs='*')
parser.add_argument('--mock',action='store_true')
parser.add_argument('--motion',action='store_true')
parser.add_argument('--dark',action='store_true')
parser.add_argument('--lang',default='en')
parser.add_argument('--release',action='store_true')
parser.add_argument('--full',action='store_true')
parser.add_argument('--clip',default='')
args=parser.parse_args() if __name__=='__main__' else None
def mock_versions():
    sys.path.insert(0,str(ROOT/'lab'))
    from catalog import INTERNAL,compile_rows
    rows=json.loads(compile_rows({v:k[1] for v,k in list(INTERNAL.items())[:3]},'internal'))
    for i,r in enumerate(rows):
        r.update(channel='public',model='yandere',name='Yandere',version=['0.4.0','0.11.0','0.8.0'][i],
                 evidence=dict(hits=21,both=18,pairs=41,uniqueClean=29,cleanAlerts=8,fullAlerts=75,fullClean=1469))
    # Additional fixtures exercise model filtering. All responses are synthetic.
    rows.extend([dict(rows[0],name='Fixture',model='fixture',version='0.1.1'),
                 dict(rows[0],name='Fixture',model='fixture',version='0.1.0'),
                 dict(rows[0],channel='internal',version='99.0.0'),
                 dict(rows[0],channel='public',version='3.9.0-alpha.1'),
                 dict(rows[0],channel='public',version='01.0.0')])
    return 'const modelVersions = '+json.dumps(rows)+';'
def route_page(page,mock=False,service=None,release=False):
    versions=mock_versions() if mock else None
    if service:page.expose_function('localFixture',service)
    def local(route):
        path=urlparse(route.request.url).path
        if path=='/api/playground':
            raise AssertionError('Unexpected API request')
        f=WEB/(path.strip('/') or 'index.html')
        assert f.is_relative_to(WEB) and f.is_file(),path
        if path=='/playground.js' and service:
            return route.fulfill(content_type='application/javascript',body="""window.DerePlayground={
              local:true,limits:{text:16384,purpose:1024},
              async scan({text,purpose,model,version}){
                const result=await localFixture({text,purpose,model,version});
                if(result.error)throw Object.assign(Error(result.error),{code:result.error});
                return {...result,device:'cpu'};
              }};""")
        if path=='/releases.js' and (mock or not release):
            return route.fulfill(body=versions or 'const modelVersions=[];',content_type='application/javascript')
        csp=json.loads((WEB/'vercel.json').read_text('utf8'))['headers'][0]['headers'][0]['value']
        route.fulfill(path=f,headers={'content-security-policy':csp})
    page.route('**/*',local)
def main():
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='msedge',headless=True)
        page=browser.new_page(reduced_motion='no-preference' if args.motion else 'reduce',color_scheme='dark' if args.dark else 'light')
        page.set_default_timeout(5000)
        page.on('pageerror',lambda e: print('ERROR',str(e)))
        page.on('console',lambda msg: print('JS',msg.text[:350]) if msg.type in ('warning','error') else None)
        route_page(page,args.mock,release=args.release)
        for view in args.views:
            slug,width,height,*extra=view.split('/')
            page.set_viewport_size(dict(width=int(width),height=int(height)))
            page.goto(BASE+'?lang='+args.lang+'#'+slug,wait_until='load')
            page.wait_for_selector('body[data-page='+slug+']')
            if extra:
                page.wait_for_timeout(230)
                page.click(extra[0])
                print('menu',page.evaluate('''() => [...document.querySelectorAll('.menu:not([hidden])')].map(e=>[e.id,e.getBoundingClientRect().toJSON()])'''))
            page.wait_for_timeout(580 if args.motion else 150)
            print(view,page.evaluate("document.documentElement.scrollWidth"))
            shot=OUT/('design'+('Mock' if args.mock else '')+slug+width+'.png')
            if args.clip:page.locator(args.clip).screenshot(path=shot)
            else:page.screenshot(path=shot,full_page=args.full)
        browser.close()
if __name__=='__main__':main()
