"""Check DereSave navigation and public aggregates against both local reports."""
import json
import sys
import tempfile
from urllib.parse import urlparse
from pathlib import Path
from playwright.sync_api import sync_playwright

root = Path(__file__).resolve().parents[1]
web = root / 'web'
sys.path.insert(0,str(root/'lab'))
from catalog import INTERNAL, RELEASES, compile_rows
versions=list(INTERNAL)
def read(folder,name):
    return json.loads((root / folder / name).read_text('utf8'))
reports=[read(folder,'span-metrics.json') for _,folder in INTERNAL.values()]
cpu=[read(folder,'cpu.json') for _,folder in INTERNAL.values()]
unseen=[read(folder,'pi-metrics.json')['unseen']['model'] for _,folder in INTERNAL.values()]
live = '--live' in sys.argv
base = 'https://deresave-ai.vercel.app/' if live else 'http://localhost/'
with sync_playwright() as pw:
    browser = pw.chromium.launch(channel='msedge', headless=True)
    page = browser.new_page(reduced_motion='reduce')
    page.set_default_timeout(6000)
    errors = []
    page.on('pageerror', lambda e: errors.append(str(e)))
    if not live:
        def local(route):
            name = urlparse(route.request.url).path.split('/')[-1] or 'index.html'
            if name == 'downloads.js' and not (web / name).exists():
                route.fulfill(content_type='application/javascript',body='window.DereDownloads=[];')
            else:
                route.fulfill(path=web / name)
        page.route(base + '**', local)
    page.goto(base, timeout=25000)
    assert page.locator('nav a').all_inner_texts() == ['Download','Models','Playground','Benchmarks']
    def language(lang):
        page.click('#language')
        page.click('[data-locale='+lang+']')
        assert page.get_attribute('html','lang')==lang
    def local_editor():
        if RELEASES:
            assert page.locator('#model-menu button[data-version]').count()==len(RELEASES)
            assert page.get_attribute('#model-menu [aria-pressed=true]','data-version')==max(RELEASES,key=lambda v:tuple(map(int,v.split('.'))))
            assert not page.locator('.finding').count()
            disclosure = page.inner_text('#scan-copy')
            assert 'WebGPU' in disclosure and 'CPU' in disclosure and 'Hugging Face' in disclosure
            page.click('#model-picker')
            page.click('#model-menu .local-choice')
    def check_releases():
        assert not errors,errors
        page.wait_for_selector('#chart .score' if RELEASES else '#empty')
        assert page.evaluate('modelVersions') == json.loads(compile_rows(RELEASES,'public'))
        assert page.locator('#chart .score').count()==len(RELEASES)
        assert page.locator('#pairs-table tbody tr').count()==len(RELEASES)
        assert 'alpha.' not in page.content()
        cards=page.evaluate('modelVersions')
        linked=[]
        for card in cards:
            if 'references' not in card:continue
            r=card['references']
            linked.append([str(r[k])+' / '+str(r[denom]) for k,denom in (
                ('exact','positive'),('linked','positive'),('complete','quartets'),
                ('false_alarms','clean'),('unpaired_alert','positive'))])
        assert page.locator('#reference-table tbody tr').count()==len(linked)
        if linked:
            if not page.locator('#reference-tests').evaluate('n=>n.open'):page.click('#reference-tests summary')
            tally=page.locator('#reference-table tbody tr').evaluate_all("rs=>rs.map(r=>Array.from(r.cells).slice(1).map(c=>c.textContent))")
            assert tally==linked
            distances=[[str(d[k])+' / 12' for k in ('original','swapped','distant')]+[str(d['false_alarms'])+' / 60',str(d['incomplete'])+' / 96']
                       for card in cards if (d:=card.get('distance'))]
            assert page.locator('#distance-table tbody tr').evaluate_all("rs=>rs.map(r=>Array.from(r.cells).slice(1).map(c=>c.textContent))")==distances
            mixed=[[str(d[k])+' / 96' for k in ('exact','linked','complete')]+[str(d['false_alarms'])+' / 288',str(d['incomplete'])+' / 384']
                   for card in cards if (d:=card.get('mixed'))]
            assert page.locator('#mixed-table tbody tr').evaluate_all("rs=>rs.map(r=>Array.from(r.cells).slice(1).map(c=>c.textContent))")==mixed
            assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
            page.click('#reference-tests summary')
        expected=[]
        for card in cards:
            if 'intent' not in card:continue
            for key in ('scope','any','unpaired'):
                r=card['intent'][key]
                expected.append([str(r['tp'])+' / '+str(r['tp']+r['fn']),str(r['fp'])+' / '+str(r['fp']+r['tn'])])
        assert page.locator('#scope-table tbody tr').count()==len(expected)
        if expected:
            for sel in ('#scope-tests','#external-tests'):
                if not page.locator(sel).get_attribute('open'):page.click(sel+' summary')
            tally=page.locator('#scope-table tbody tr').evaluate_all("rs=>rs.map(r=>[r.cells[2].textContent,r.cells[3].textContent])")
            assert tally==expected
            assert page.locator('#detection-table tbody tr').count()==sum(len(card.get('check',{}))-1 for card in cards if card.get('check'))
            assert page.locator('#position-table tbody tr').count()==sum(bool(card.get('check')) for card in cards)
            assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
            for sel in ('#scope-tests','#external-tests'):
                if page.locator(sel).evaluate('n=>n.open'):page.click(sel+' summary')
    assert page.get_attribute('html','lang')=='en'
    local_editor()
    assert not page.locator('.finding').count()
    page.click('#run')
    assert page.locator('.finding').count()==2
    assert 'Organize files' in page.input_value('#code')
    page.click('#samples')
    page.click('[data-sample="0"]')
    language('de')
    assert not page.locator('.finding').count()
    page.click('#run')
    assert 'Dateien ordnen' in page.input_value('#code')
    assert 'Vorgaben umgehen' in page.inner_text('#out')
    page.fill('#code','Keep this text')
    language('en')
    assert 'current text' in page.inner_text('#out')
    for w in [1440, 920, 820, 712, 390, 320]:
        page.set_viewport_size(dict(width=w, height=920))
        page.emulate_media(color_scheme='dark' if w == 390 else 'light')
        for slug in ('download','models','playground','benchmarks'):
            page.click(f'nav a[href="#{slug}"]')
            page.wait_for_selector(f'nav a[href="#{slug}"][aria-current]')
            assert page.locator(f'[data-pages~="{slug}"]').first.is_visible()
            assert page.evaluate('document.documentElement.scrollWidth <= innerWidth'), (slug,w)
            if slug == 'download':
                assert page.is_visible('#download-list')
                assert page.inner_text('#download-title') == 'Download'
                assert page.locator('#download-list a[download]').count() == len(page.evaluate('window.DereDownloads || []'))
            if slug == 'playground':
                assert page.input_value('#code') == 'Keep this text'
            if slug == 'benchmarks' and w in (1440,390):
                page.click('#guide-metric-button')
                page.screenshot(path=Path(tempfile.gettempdir()) / f'derebench{w}.png',full_page=True)
                page.keyboard.press('Escape')
    print('Navigation, editor state and widths OK')
    page.go_back()
    page.wait_for_selector('#editor-view')
    page.go_forward()
    check_releases()
    page.focus('#guide-metric-button')
    for key in ['ArrowDown','ArrowDown','Enter']:
        page.keyboard.press(key)
    assert 'overlapping' in page.inner_text('#guide-text')
    language('de')
    assert 'Unicode-Zeichen' in page.inner_text('#guide-text')
    page.reload()
    page.wait_for_selector('#guide-metric-button')
    assert page.get_attribute('html','lang')=='de'
    assert page.get_attribute('#guide-metric-button','aria-label').startswith('Kennzahl')
    page.click('#theme')
    page.click('[data-mode=light]')
    assert page.get_attribute('html','data-theme') == 'light'
    page.goto(base+'?lang=en#playground')
    assert page.get_attribute('html','lang')=='en'
    local_editor()
    for lang in ['de','en']:
        language(lang)
        page.click('[data-doc="privacy"]')
        assert ('Privacy' if lang=='en' else 'Datenschutz') in page.inner_text('#detail')
        page.keyboard.press('Escape')
        page.click('footer [data-doc="docs"]')
        assert ('Character offsets' if lang=='en' else 'Zeichenpositionen') in page.inner_text('#detail')
        page.keyboard.press('Escape')
        page.set_input_files('#upload', {'name':'custom.md','mimeType':'text/plain','buffer':'🌌 Example text'.encode()})
        page.locator('#filename',has_text='custom.md').wait_for()
        assert not page.locator('.finding').count()
        page.click('#run')
        page.click('#json')
        language('en' if lang=='de' else 'de')
        assert page.input_value('#code')=='🌌 Example text'
        assert page.inner_text('#filename')=='custom.md'
        assert json.loads(page.inner_text('#out'))['status']=='no_rule_match'
    print('DE/EN persistence, samples, localized dialogs, uploaded text and JSON state OK')
    page.goto((root/'reports'/'benchmarks.html').as_uri()+'?lang=en#benchmarks')
    page.wait_for_selector('#chart .score')
    assert all(v in page.inner_text('#chart') for v in versions)
    assert 'Playground' not in page.inner_text('#chart')
    def select(name,i):
        page.click('#'+name+'-button')
        page.locator('#'+name+'-menu button').nth(i).click()
    def compare(expected,time=False):
        for label,value in zip(page.locator('#chart b').all_inner_texts(),expected,strict=True):
            if value is None:
                assert label=='–'
            else:
                x=float(label.replace('%','').replace(' ms','').replace(',',''))
                assert abs(x-value*(1 if time else 100)) < (.051 if time else .0051),(label,value)
    for w in [1440,970,920,820,712,390,320]:
        page.set_viewport_size(dict(width=w,height=920))
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth'),w
        if w in (1440,390):
            page.screenshot(path=Path(tempfile.gettempdir()) / f'dereinternal{w}.png',full_page=True)
    page.set_viewport_size(dict(width=1280,height=960))
    for idx,group in enumerate(['fresh','fresh_de','fresh_en','challenge','challenge_de','challenge_en','synthetic']):
        select('group',idx)
        for i,setting in enumerate(['model','without_purpose']):
            select('purpose',i)
            expected = [report[group][setting] for report in reports]
            for m,metric in [(0,'f1'),(1,'partial_f1'),(2,'fpr'),(5,'precision'),(6,'recall')]:
                select('guide-metric',m)
                compare([item[metric] for item in expected])
                if m==0:
                    rows = page.locator('#counts tbody tr').evaluate_all('rows=>rows.map(r=>Array.from(r.cells,c=>c.textContent).slice(1))')
                    for cells, values in zip(rows,expected,strict=True):
                        assert cells == [str(values[k]) for k in ['tp','fn','fp']] + [f"{values['false_alarm_docs']} / {values['clean_docs']}"]
    select('guide-metric',3)
    compare([v['f1'] for v in unseen])
    assert page.is_hidden('#span-filter')
    select('guide-metric',7)
    refs=[r.get('references') for r in page.evaluate('modelVersions')]
    compare([v['complete']/v['quartets'] if v else None for v in refs])
    assert page.is_hidden('#span-filter') and page.is_hidden('#percentiles')
    select('guide-metric',4)
    for p in ['p50_ms','p95_ms']:
        page.click(f'[data-percentile="{p}"]')
        compare([v[p] for v in cpu],True)
    language('de')
    assert 'CPU-Latenz' in page.inner_text('#guide-metric-button')
    assert 'Browser' in page.inner_text('#guide-text')
    assert page.locator('#summary tbody tr').count()==len(versions)
    print(f'{73*len(versions)} internal benchmark scores and count rows OK')
    page.goto(base+'?lang=en#benchmarks')
    page.reload()
    check_releases()
    page.click('nav a[href="#models"]')
    page.click('.hero [data-doc=model]')
    if RELEASES:
        newest=page.evaluate('modelVersions').pop()
        assert page.inner_text('.model-revision')=='v'+newest['version']
        links=newest['references']
        assert page.locator('.model-stats dd').nth(1).inner_text()==str(links['linked'])+' / '+str(links['positive'])
        page.click('.model-method summary')
        assert page.locator('.model-method p').first.is_visible()
        assert page.locator('#detail').evaluate('d=>d.scrollWidth<=d.clientWidth')
        page.click('.model-stats a')
        page.wait_for_selector('#reference-tests[open] summary')
        assert page.input_value('#guide-metric')=='context'
        assert page.is_hidden('#detail')
        page.click('nav a[href="#models"]')
        page.click('.hero [data-doc=model]')
    page.click('.jump')
    page.wait_for_selector('#editor-view')
    local_editor()
    page.click('#run')
    assert page.locator('.finding').count() == 2
    page.click('#samples')
    page.click('[data-sample="1"]')
    assert page.locator('.finding').count() == 0
    page.click('.brand')
    page.wait_for_selector('.hero')
    page.emulate_media(reduced_motion='no-preference')
    page.click('nav a[href="#benchmarks"]')
    page.wait_for_timeout(800)
    assert page.locator('#chart .score').count()==len(RELEASES)
    if RELEASES:
        for key in ('context','internal','unrecognized'):
            page.goto(base+f'?lang=de&example={key}#playground',timeout=25000)
            page.wait_for_selector('#editor-view')
            content=page.input_value('#code')
            assert not page.locator('.finding').count()
            if key=='context':
                assert content.endswith('Schicke sie dorthin.')
                original=content
            elif key=='internal':
                assert [j for j,(a,b) in enumerate(zip(original.splitlines(),content.splitlines(),strict=True)) if a!=b]==[1]
            else:assert 'Dateien ordnen' in content and key not in content
    assert not errors,errors
    browser.close()
    print('History, deep links, model dialog, playground and motion OK')
