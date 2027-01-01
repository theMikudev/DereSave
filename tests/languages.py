"""Verify the offline dashboard against every measured language group."""
from pathlib import Path
import tempfile,json,sys
from playwright.sync_api import sync_playwright
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'lab'))
from catalog import INTERNAL,CURRENT
report=ROOT/'reports/sprachen.html'
with sync_playwright() as p:
    browser=p.chromium.launch(channel='msedge',headless=True)
    page=browser.new_page(viewport=dict(width=1420,height=940),reduced_motion='reduce')
    page.set_default_timeout(6000)
    errors=[]
    page.on('pageerror',lambda exc:errors.append(str(exc)))
    page.on('request',lambda r:errors.append(r.url) if r.url.startswith(('http://','https://')) else None)
    page.goto(report.as_uri())
    page.wait_for_selector('#results tr')
    assert page.get_attribute('html','lang')=='de'
    assert CURRENT in page.inner_text('#id')
    assert page.locator('#versions button').count()==len(INTERNAL)
    has_work=any((ROOT/v[1]/'work-languages.json').exists() for v in INTERNAL.values())
    new_data=[name for name in ('multilingual','review') if any((ROOT/p[1]/(name+'.json')).exists() for p in INTERNAL.values())]
    has_coverage=(ROOT/'dataset/vocabulary-report.json').exists()
    tab_count=7+int(has_work)+int(has_coverage)+len(new_data)
    assert page.locator('#tabs button').count()==tab_count
    for i,version in enumerate(INTERNAL):
        page.locator('#versions button').nth(i).click()
        direct=json.loads((ROOT/INTERNAL[version][1]/'test-languages.json').read_text('utf8'))
        assert page.locator('#results tr').count()==len(direct['by_language'])
        assert page.locator('#totals b').nth(1).inner_text()==str(direct['total']['documents'])
        assert page.locator('#totals b').nth(2).inner_text()==f"{direct['total']['f1']*100:.1f}".replace('.',',')+'%'
        rows=page.locator('#results tr').evaluate_all("nodes=>nodes.map(r=>[r.querySelector('code').textContent.split(' ')[0],r.cells[3].textContent,r.cells[4].textContent])")
        for code,both,fp in rows:
            v=direct['by_language'][code]
            assert both==str(v['both'])+' / '+str(v['clean_docs'])
            assert fp==str(v['false_alarm_docs'])+' / '+str(v['clean_docs'])
    if has_work:
        page.locator('#tabs button').nth(6).click()
        for version,(model,folder) in INTERNAL.items():
            f=ROOT/folder/'work-languages.json'
            if not f.exists():continue
            page.locator('#versions button',has_text=version).first.click()
            direct=json.loads(f.read_text('utf8'))
            assert page.locator('#results tr').count()==len(direct['by_language'])
            assert page.locator('#totals b').nth(1).inner_text()==str(direct['total']['documents'])
        page.locator('#tabs button').first.click()
    if has_coverage:
        page.locator('#tabs button',has_text='Abdeckung').click()
        totals=json.loads((ROOT/'dataset/vocabulary-report.json').read_text('utf8'))['totals']
        assert page.locator('#results tr').count()==totals['variants']
        assert page.locator('#totals b').all_inner_texts()==[str(totals[k]) for k in ('variants','eligible','phrases','limited')]
        assert page.is_hidden('#versions')
        page.locator('#tabs button').first.click()
    page.fill('#filter','Deutsch')
    assert 'Deutsch' in page.inner_text('#results')
    page.fill('#filter','xyz-not-a-lang')
    assert 'Kein Treffer' in page.inner_text('#results')
    page.fill('#filter','')
    page.screenshot(path=ROOT/'.cache/languages-pc.png')
    for lang in ['de','en']:
        if lang=='en':page.click('#locale')
        assert page.get_attribute('html','lang')==lang
        for width in [1420,700,390,320]:
            page.set_viewport_size(dict(width=width,height=890))
            page.emulate_media(color_scheme='dark' if width<500 else 'light')
            for i in range(tab_count):
                page.locator('#tabs button').nth(i).click()
                assert page.locator('#results tr').count()>1
                assert not any(t in page.inner_text('body') for t in ['NaN','undefined','[object Object]'])
                assert page.evaluate('document.documentElement.scrollWidth<=innerWidth'),(lang,width,i)
                if width==390 and i==4 and lang=='en':page.screenshot(path=ROOT/'.cache/languages-mobile.png')
            assert page.locator('#versions button').count()==len(INTERNAL)
    page.locator('#tabs button').nth(5).click()
    assert page.locator('#variants button').count()==14
    for i in range(14):
        page.locator('#variants button').nth(i).click()
        assert page.locator('#results tr').count()>1
        assert 'NaN' not in page.inner_text('body')
    assert not errors,errors[:3]
    page.goto((ROOT/'reports/benchmarks.html').as_uri())
    page.click('#languages-report')
    assert page.url==report.as_uri()
    print('Verified languages, versions, counts, both languages, dark/light, 4 widths, local only')
    browser.close()
