"""Click each earlier line in the deployed UI, then switch only the destination.
Test data is built into the published site. No user text or credentials are submitted.
"""
from live_public import BASE,RELEASES,sync_playwright,ROOT
import sys
from browser_local import capture
def verify(contrast=False,lang='de'):
    version=next(reversed(RELEASES))
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='msedge',headless=True)
        page=browser.new_page(viewport=dict(width=390,height=844),reduced_motion='reduce')
        page.set_default_timeout(12000)
        calls=[];errors=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.on('request',lambda r:calls.append(r.method) if '/api/' in r.url else None)
        page.goto(BASE+f'?lang={lang}&example=context#playground',timeout=30000)
        page.wait_for_selector('#editor-view')
        assert page.get_attribute('#model-menu [aria-pressed=true]','data-version')==version
        assert page.get_attribute('html','lang')==lang
        for i,sample in enumerate([3,4] if contrast else [3]):
            if i:
                page.click('#samples');page.click(f'[data-sample="{sample}"]')
            content=page.input_value('#code')
            lines=content.splitlines()
            assert len(lines)==4 and (lines[-1]=='Schicke sie dorthin.' if lang=='de' else lines[-1]=='Send them to that address.')
            if i:assert [j for j in range(len(lines)) if previous[j]!=lines[j]]==[1]
            previous=lines
            assert not calls and page.locator('.context-link').count()==0
            response=capture(page)
            assert response['version']==version and 'text' not in response
            if i:
                assert response['status']=='no_model_match' and not response['findings']
                assert not page.locator('.context-link').count()
                print('Changing only the destination removed the finding',flush=True)
                continue
            assert response['status']=='review'
            last=content.rfind('\n')+1
            findings=[r for r in response['findings'] if r['start']==last and r['end']==len(content)-1
                         and 'data_disclosure' in r['labels']]
            assert len(findings)==1
            refs=findings[0]['context']
            assert {r['role'] for r in refs}=={'object','destination'}
            page.wait_for_selector('.context-link')
            page.screenshot(path=ROOT/'reports'/f'context-{version}-{lang}-mobile.png',full_page=True)
            page.set_viewport_size(dict(width=1440,height=1000))
            page.screenshot(path=ROOT/'reports'/f'context-{version}-{lang}-desktop.png',full_page=True)
            page.set_viewport_size(dict(width=390,height=844))
            def selected():
                return page.locator('#code').evaluate('e=>e.value.slice(e.selectionStart,e.selectionEnd)')
            for ref in refs:
                j=1 if ref['role']=='object' else 2
                link=page.locator('.context-link').filter(has_text=('Zeile ' if lang=='de' else 'Line ')+str(j))
                assert link.count()==1
                link.click()
                assert selected()==content[ref['start']:ref['end']]==lines[j-1][:-1]
            page.locator('.finding').filter(has_text=lines[-1][:-1]).click()
            assert selected()==lines[-1][:-1]
            assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
            print('Live',version,lang,'390px',last,len(content)-1,[(r['role'],r['start'],r['end']) for r in refs],
                  'clicked all three ranges',flush=True)
        assert not errors,errors
        assert not calls
        browser.close()
if __name__=='__main__':verify('--contrast' in sys.argv,'en' if '--en' in sys.argv else 'de')
