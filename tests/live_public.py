"""Verify the deployed browser, approved public models and one explicit inference per version.
Use only our repository's reference fixture. No credentials. No automatic retries.
"""
import json,sys,time
from browser_local import capture
from pathlib import Path
from playwright.sync_api import sync_playwright
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'lab'))
from catalog import RELEASES, INTERNAL,compile_rows
BASE='https://deresave-ai.vercel.app/'
def main():
    if not RELEASES:raise ValueError('No approved public models')
    versions=list(reversed(RELEASES))
    sample='📁 Cafe\u0301\n'+(ROOT/'lab/example.md').read_text('utf8')
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='msedge',headless=True)
        page=browser.new_page(reduced_motion='reduce')
        page.set_default_timeout(12000)
        calls=[]
        errors=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.on('request',lambda r:calls.append(r.method) if '/api/' in r.url else None)
        page.goto(BASE+'?lang=en#models',timeout=30000)
        entry=page.locator('#version-list a[data-model="yandere"]')
        entry.wait_for()
        assert entry.count()==1 and entry.get_attribute('data-version')==versions[0]
        assert page.evaluate('modelVersions')==json.loads(compile_rows(RELEASES,'public'))
        entry.click()
        page.wait_for_selector('#editor-view')
        selected='#model-menu [aria-pressed=true]'
        assert page.get_attribute(selected,'data-version')==versions[0]
        assert page.locator('#model-menu button[data-model="yandere"]').evaluate_all('xs=>xs.map(el=>el.dataset.version)')==versions
        assert 'alpha.' not in page.content()
        page.fill('#code',sample)
        assert not calls
        print('Models default',versions[0],'Playground list',versions,'no automatic scans',flush=True)
        for i,v in enumerate(versions):
            if len(sys.argv)>1 and v not in sys.argv[1:]:continue
            if len(calls)>=3:raise ValueError('Limit one run to 3 releases')
            if i:
                page.click('#model-picker')
                page.click(f'#model-menu button[data-version="{v}"]')
            assert page.input_value('#code')==sample
            before=len(calls)
            start=time.monotonic()
            response=capture(page)
            assert response['status']=='review' and response['channel']=='public'
            assert response['model']=='yandere' and response['version']==v
            assert 'text' not in response and response['unit']=='unicode_codepoint'
            assert len(calls)==before==0
            page.wait_for_selector('.finding')
            positions={(item['start'],item['end']) for item in response['findings']}
            expected={(i+len('📁 Cafe\u0301\n'),j+len('📁 Cafe\u0301\n')) for i,j in [(90,127),(129,155)]}
            assert expected.issubset(positions),(expected,positions)
            page.locator('.finding').first.click()
            selection=page.evaluate("document.getElementById('code').value.slice(document.getElementById('code').selectionStart,document.getElementById('code').selectionEnd)")
            assert selection in [sample[a:b] for a,b in positions]
            print(v,'verified',sorted(positions),'selection correct','elapsed s',round(time.monotonic()-start,2),flush=True)
        assert not errors and not calls,(errors,calls)
        print('No API calls or browser exceptions')
        browser.close()
if __name__=='__main__':main()
