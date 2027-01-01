"""Exercise browser-only scans, local progress and package links with zero model downloads."""
import sys
from pathlib import Path
from urllib.parse import urlparse

from playwright.sync_api import sync_playwright

root = Path(__file__).resolve().parents[1]
web = root / 'web'
base = 'https://dere.test/'
downloads = """
window.DereDownloads = modelVersions.map(({name,model,version})=>({
  model,name,version,bytes:25105017,browserBytes:124512341,
  filename:model+'-'+version+'.zip',sha256:'0123456789abcdef'.repeat(4),
  url:'/models/'+model+'-'+version+'.zip'
}));
window.DereDownloads.push({...DereDownloads[0],version:'0.3.1-alpha.1'});
"""
runtime = """
Object.defineProperty(navigator,'clipboard',{value:{writeText:async text=>{window.copied=text}}});
window.scans=[];
window.DerePlayground={local:true,scan(args){
  scans.push(args);
  return new Promise((resolve,reject)=>{
    window.progress=args.onProgress;
    window.fail=code=>reject(Object.assign(new Error(code),{code}));
    window.finish=device=>{
      const lines=args.text.split('\\n'),end=Array.from(args.text).length;
      resolve({device,status:'review',findings:[{
        start:end-Array.from(lines.at(-1)).length,end,labels:['data_disclosure'],range_type:'span',
        context:[{start:0,end:Array.from(lines[0]).length,role:'object'}]
      }]});
    };
    args.signal.addEventListener('abort',()=>window.fail('cancelled'));
    window.progress({phase:'download',loaded:10,total:40,device:'pending'});
  });
}};
"""


def local(route):
    req = route.request
    url = urlparse(req.url)
    name = url.path.strip('/') or 'index.html'
    if req.method != 'GET' or url.hostname != 'dere.test' or '/' in name:
        errors.append((req.method, url.hostname, name))
        return route.abort()
    if name in ('downloads.js', 'playground.js'):
        route.fulfill(content_type='application/javascript', body=downloads if name == 'downloads.js' else runtime)
    else:
        route.fulfill(path=web / name)


with sync_playwright() as pw:
    browser = pw.chromium.launch(channel='msedge', headless=True)
    page = browser.new_page(reduced_motion='reduce')
    page.set_default_timeout(4000)
    errors = []
    page.on('pageerror', lambda e: errors.append(str(e)))
    page.route('**/*', local)

    def verify_view(label):
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth'), label
        if '--screens' in sys.argv:
            page.screenshot(path=root / '.cache' / ('design' + label + '.png'), full_page=True)

    for width, lang in [(1440, 'en'), (820, 'de'), (712, 'en'), (390, 'de'), (320, 'de')]:
        page.set_viewport_size(dict(width=width, height=800))
        page.emulate_media(color_scheme='dark' if width == 390 else 'light')
        page.goto(base + f'?lang={lang}&width={width}&example=context#download')
        assert not errors, errors
        entries = page.locator('#download-list a[download]')
        versions = page.evaluate('modelVersions.map(v=>v.version).reverse()')
        assert entries.count() == len(versions) > 0
        assert 'alpha' not in page.inner_text('#download-list')
        for link, version in zip(entries.all(), versions, strict=True):
            assert link.get_attribute('download') == f'yandere-{version}.zip'
            assert link.get_attribute('href') == f'/models/yandere-{version}.zip'
        assert '25.1 MB' in page.inner_text('#download-list').replace(',', '.')
        page.click('#verify summary')
        assert page.inner_text('#verify code') == 'node run.mjs SKILL.md'
        verify_view('download' + str(width))
        page.locator('.checksum button').first.click()
        assert page.evaluate('window.copied') == '0123456789abcdef' * 4
        page.click('nav a[href="#playground"]')
        assert '124.5 MB' in page.inner_text('#scan-copy').replace(',', '.')
        assert 'WebGPU' in page.inner_text('#scan-copy') and 'CPU' in page.inner_text('#scan-copy')
        assert page.evaluate('scans.length') == 0
        page.click('#run')
        assert page.locator('#out progress').count(), (page.inner_text('#out'), errors, width)
        assert page.eval_on_selector('#out progress', 'p=>p.position') == .25
        verify_view('loading' + str(width))
        page.click('#run')
        assert page.evaluate('scans[0].signal.aborted')
        assert not page.locator('#out progress').count()
        assert not errors, errors

    page.goto(base + '?lang=en&example=context#playground')
    assert page.input_value('#code').endswith('Send them to that address.')
    page.fill('#code', '🌙 Example\nReview this\nSend them to that address.')
    page.fill('#task', 'Review the text')
    assert page.evaluate('scans.length') == 0
    page.click('#run')
    assert page.evaluate('scans[0].version') == versions[0]
    assert page.evaluate('scans[0].purpose') == 'Review the text'
    page.evaluate("window.progress({phase:'prepare',device:'webgpu'})")
    assert 'WebGPU' in page.inner_text('#out')
    page.evaluate("window.progress({phase:'scan',device:'webgpu'})")
    assert 'Checking' in page.inner_text('#out')
    page.evaluate("window.progress({phase:'fallback',device:'cpu'})")
    assert 'CPU' in page.inner_text('#out')
    page.evaluate("finish('cpu')")
    page.click('.context-link')
    assert page.eval_on_selector('#code', 't=>t.value.substring(t.selectionStart,t.selectionEnd)') == '🌙 Example'
    assert 'CPU' in page.inner_text('#result-mode')
    page.click('#model-picker')
    page.locator('#model-menu .release-choice').last.click()
    assert page.evaluate('scans.length') == 1
    page.click('#run')
    assert page.evaluate('scans[1].version') == versions[-1]
    page.evaluate("finish('webgpu')")
    assert 'WebGPU' in page.inner_text('#result-mode')
    page.click('#run')
    page.fill('#code', 'User edit')
    assert page.evaluate('scans[2].signal.aborted')
    for error in ['load_failed', 'unsupported', 'integrity', 'local_failed']:
        page.click('#run')
        page.evaluate('code=>fail(code)', error)
        page.wait_for_selector('.warning')
        assert 'Local rules' in page.inner_text('#out') or 'verification' in page.inner_text('#out')
    page.evaluate('DerePlayground.local=false')
    page.click('#run')
    assert 'Reload the page' in page.inner_text('#out')
    assert page.evaluate('scans.length') == 7
    assert not errors, errors
    browser.close()
    print('Local scans, no uploads, CPU/WebGPU, linked ranges, failure paths and package checks OK')
