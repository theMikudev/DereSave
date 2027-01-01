"""Functional browser checks for the catalog, privacy boundaries, local model states and local demo.
All requests are handled by test fixtures. No real inference, network access or credentials.
"""
from design import route_page,BASE,OUT,sync_playwright
import json

def main():
    failures=[]
    progress=OUT/'design-check.log'
    progress.write_text('Started\n','utf8')
    def stage(*parts):
        with progress.open('a',encoding='utf8') as stream:
            print(*parts,file=stream)
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='msedge',headless=True)
        def new(mock=False,service=None,lang='en',route='top'):
            stage('Open',route,mock)
            p=browser.new_page(viewport={'width':1360,'height':910},reduced_motion='reduce')
            p.set_default_timeout(6000)
            p.on('pageerror',lambda err:failures.append(str(err)))
            p.on('console',lambda msg:failures.append(msg.text) if 'Content Security Policy' in msg.text else None)
            route_page(p,mock,service)
            p.goto(BASE+'?lang='+lang+'#'+route)
            p.wait_for_selector('body[data-page='+route+']')
            return p
        def switch(p,locale):
            p.click('#language')
            p.click('[data-locale='+locale+']')
            assert p.get_attribute('html','lang')==locale
        def choose(p,selector):
            p.click('#model-picker')
            p.click('#model-menu '+selector)
        def navigate(p,name):
            p.click('nav a[href="#'+name+'"]')
            p.wait_for_selector('body[data-page='+name+']')
        def viewport(p,width,height=900):
            stage('width',width)
            p.set_viewport_size(dict(width=width,height=height))
            p.wait_for_timeout(40)
        def fits(p,check,locator):
            assert p.evaluate('document.documentElement.scrollWidth<=innerWidth'),check
            if locator:
                box=p.locator(locator).first.bounding_box()
                assert box, (check,locator)
                assert -1<=box['x'] and box['x']+box['width']<=p.viewport_size['width']+1,(check,box)
        def checked(p,text,value):
            assert text in p.inner_text(value),(text,p.inner_text(value))
        # Page without releases and the local scanner.
        p=new()
        assert p.locator('#model-menu > button').count()==1
        assert p.locator('.finding').count()==0
        assert p.evaluate('scrollY')==0
        p.click('#run')
        assert p.locator('.finding').count()==2
        assert p.locator('#motion').is_hidden()
        p.click('.finding >> nth=1')
        assert p.evaluate("code.value.slice(code.selectionStart,code.selectionEnd)") in p.locator('.finding .snippet').nth(1).inner_text()
        switch(p,'de');checked(p,'Vorgaben umgehen','#out')
        p.fill('#code','😀 Neue Notizen')
        switch(p,'en');checked(p,'current text','#out')
        p.click('#run');p.click('#json')
        assert json.loads(p.inner_text('#out'))['status']=='no_rule_match'
        p.set_input_files('#upload',dict(name='überblick.md',mimeType='text/plain',buffer='Überblick 🌐\r\n测试'.encode()))
        p.locator('#filename',has_text='überblick.md').wait_for()
        assert p.input_value('#code')=='Überblick 🌐\n测试'
        p.click('#run');p.click('#json');switch(p,'de')
        assert json.loads(p.inner_text('#out'))['status']=='no_rule_match'
        assert p.input_value('#code')=='Überblick 🌐\n测试'
        p.click('#theme');p.click('[data-mode=dark]')
        assert p.get_attribute('html','data-scheme')=='dark'
        p.click('#theme');p.click('[data-mode=system]')
        p.emulate_media(color_scheme='dark')
        p.wait_for_selector('html[data-scheme=dark]')
        p.emulate_media(color_scheme='light')
        p.wait_for_selector('html[data-scheme=light]')
        p.click('#samples');p.click('[data-sample="0"]')
        for w in [1440,1024,840,820,701,680,532,411,390,350,320]:
            viewport(p,w)
            for route in ['models','playground','download','benchmarks']:
                navigate(p,route)
                fits(p,(w,route),'nav')
                if route=='playground':
                    assert p.evaluate("code.scrollWidth<=code.clientWidth+1"),w
                    assert p.evaluate("Math.abs(code.scrollHeight-mirror.scrollHeight)<=1"),w
                    p.click('#samples');fits(p,(w,route),'#presets')
                    p.keyboard.press('Escape')
                if route=='models':
                    fits(p,(w,route),'.actions')
                if route=='benchmarks':
                    assert p.locator('#empty').is_visible()
                    assert not p.locator('#summary').is_visible()
                    p.focus('#guide-metric-button')
                    for key in ['ArrowDown','ArrowDown','Enter']:p.keyboard.press(key)
                    checked(p,'Unicode-Zeichen','#guide-text')
        print('Local demo, file decoding, language, keyboard, layout and themes OK',flush=True)
        p.close()
        calls=[]
        state={'status':200}
        text='😀 Übersicht · 中文\nTeil αß Sätze bitte.\nEnde'
        a=text.index('α');b=text.index(' bitte');c=text.index('Ende')
        def service(body):
            stage('fixture',state)
            calls.append(body)
            assert set(body)=={'model','version','text','purpose'}
            assert body['model'] in ('yandere','fixture')
            if state['status']!=200:
                return {'error':state.get('error')}
            result=dict(model=body['model'],version=body['version'],channel='public',unit='unicode_codepoint',
                status='incomplete',observations=[{'kind':'test'}],purpose_source='provided',findings=[
                  dict(start=a,end=b,labels=['out_of_scope'],range_type='span'),
                  dict(start=a+2,end=b+1,labels=['risk_candidate'],range_type='candidate'),
                  dict(start=c,end=len(text),labels=['prompt_injection','unauthorized_action'],range_type='window',context=[dict(start=a,end=b,role='destination')])])
            if state.get('invalid'):result['findings'][0]['end']=100000
            return result
        p=new(True,service,route='models')
        assert not calls and p.locator('#version-list .entry').count()==2
        assert p.locator('#version-list [data-model=yandere]').get_attribute('data-version')=='0.11.0'
        assert p.locator('#version-list [data-model=fixture]').get_attribute('data-version')=='0.1.1'
        assert p.locator('#model-menu > button').count()==6
        assert not p.locator('#model-menu [data-version="99.0.0"]').count()
        stage('Yandere')
        p.click('#version-list [data-model=yandere]')
        p.wait_for_selector('#editor-view')
        assert p.locator('#purpose-row').is_visible()
        checked(p,'0.11.0','#model-picker')
        checked(p,'Hugging Face','#scan-copy')
        assert 'Vercel' not in p.inner_text('#out')
        assert p.evaluate("document.querySelector('#scan-notice').getBoundingClientRect().bottom<=document.querySelector('.workspace').getBoundingClientRect().top")
        p.click('#samples');p.click('[data-sample="1"]')
        p.set_input_files('#upload',dict(name='input.md',mimeType='text/plain',buffer=text.encode()))
        p.locator('#filename',has_text='input.md').wait_for()
        p.fill('#task','Check the text')
        switch(p,'de');switch(p,'en')
        assert not calls and p.input_value('#code')==text
        choose(p,'[data-version="0.8.0"]')
        assert not calls and p.input_value('#task')=='Check the text'
        p.click('#run')
        p.wait_for_selector('.finding')
        assert len(calls)==1 and calls[0]==dict(model='yandere',version='0.8.0',text=text,purpose='Check the text')
        assert p.locator('.finding').count()==3
        assert p.locator('mark').count()==2
        checked(p,'Incomplete scan','#out')
        checked(p,'Candidate passage','#out')
        checked(p,'Review the wider range','#out')
        checked(p,'Outside the task','#out')
        p.locator('.finding').first.click()
        assert p.evaluate('code.value.slice(code.selectionStart,code.selectionEnd)')==text[a:b]
        p.locator('.finding').last.click()
        p.wait_for_selector('.context-link')
        checked(p,'Destination','#out')
        p.click('.context-link')
        assert p.evaluate('code.value.slice(code.selectionStart,code.selectionEnd)')==text[a:b]
        p.click('#json')
        assert json.loads(p.inner_text('#out'))['version']=='0.8.0'
        switch(p,'de')
        assert json.loads(p.inner_text('#out'))['findings'][0]['start']==a
        p.click('#overview');checked(p,'Außerhalb des Auftrags','#out');checked(p,'Ziel · Zeile','#out')
        choose(p,'.local-choice')
        assert p.locator('#purpose-row').is_hidden()
        p.click('#run');assert len(calls)==1
        navigate(p,'models')
        p.click('.hero [data-doc=model]');p.click('.jump')
        p.wait_for_selector('#editor-view')
        checked(p,'0.11.0','#model-picker')
        assert p.input_value('#code')==text
        stage('long task')
        p.fill('#task','😺'*257)
        assert p.is_disabled('#run') and '1 KiB' in p.inner_text('#chars')
        p.fill('#task','')
        stage('long doc')
        p.fill('#code','😺'*4097)
        assert p.is_disabled('#run') and '16 KiB' in p.inner_text('#chars')
        p.fill('#code',text)
        assert p.is_enabled('#run') and len(calls)==1
        p.click('footer [data-doc=privacy]');checked(p,'Hugging Face','#detail')
        p.keyboard.press('Escape')
        navigate(p,'benchmarks')
        assert p.locator('#pairs-table tbody tr').count()==5
        assert p.locator('#summary tbody tr').count()==5
        checked(p,'21 / 41','#pairs-table')
        checked(p,'29','#pairs-caption')
        assert '99.0.0' not in p.inner_text('#comparison')
        for w in [1440,1024,900,821,820,745,701,640,550,450,390,351,320]:
            viewport(p,w)
            for route in ['models','playground','download','benchmarks']:
                navigate(p,route)
                fits(p,(w,route),'nav')
                if route=='playground':
                    p.click('#model-picker')
                    fits(p,(w,route),'#model-menu')
                    p.keyboard.press('Escape')
                if route=='models':fits(p,(w,route),'.actions')
                if route=='benchmarks':
                    for name in ['guide-metric','group','purpose']:
                        p.click('#'+name+'-button')
                        fits(p,(w,route,name),'#'+name+'-menu')
                        p.keyboard.press('Escape')
        assert len(calls)==1
        print('Stable model and release filters, consent, Unicode ranges, limits, benchmark evidence and menus OK',flush=True)
        viewport(p,1360)
        switch(p,'en');navigate(p,'playground')
        for key,expected in [('load_failed','load the model'),('unsupported','newer browser'),('integrity','verification'),
                             ('local_failed','stopped'),('unknown_release','version'),('too_large','16 KiB'),
                             ('timeout','timed out'),('invalid_input','optional task')]:
            before=len(calls)
            state.update(status=400,error=key)
            p.click('#run')
            p.wait_for_selector('.status-card.warning')
            checked(p,expected,'#out')
            assert len(calls)==before+1 and not p.locator('.finding').count()
            assert p.input_value('#code')==text and p.get_attribute('#run','disabled') is None
        stage('invalid')
        state.update(status=200,invalid=True)
        p.click('#run');p.wait_for_selector('.status-card.warning')
        checked(p,'unavailable','#out')
        assert p.is_disabled('#copyBtn')
        # A pending response must not be able to replace a different or edited document.
        stage('cancel handler')
        p.evaluate("""() => {
          window.savedScan=window.DerePlayground.scan;
          window.DerePlayground.scan=options=>new Promise((resolve,reject)=>{
            options.signal.addEventListener('abort',()=>{window.abortCount=(window.abortCount||0)+1;reject(new DOMException('Aborted','AbortError'));});
          });
        }""")
        before=len(calls)
        stage('pending')
        p.click('#run');p.wait_for_selector('.wait')
        checked(p,'Cancel','#run');p.click('#run')
        assert p.evaluate('window.abortCount')==1
        p.click('#run');p.wait_for_selector('.wait');p.fill('#code','Other')
        assert p.evaluate('window.abortCount')==2
        assert p.input_value('#code')=='Other'
        p.click('#run');p.wait_for_selector('.wait');choose(p,'.local-choice')
        assert p.evaluate('window.abortCount')==3
        assert len(calls)==before and p.input_value('#code')=='Other'
        p.evaluate('() => {window.DerePlayground.scan=window.savedScan}')
        print('All browser error states, no automatic retries and cancellation race checks OK',flush=True)
        stage('enter motion')
        p.click('.brand')
        p.wait_for_selector('.hero')
        p.emulate_media(reduced_motion='no-preference')
        p.wait_for_selector('#motion')
        p.click('#motion')
        checked(p,'Yandere','#model-title')
        assert p.get_attribute('#motion','aria-label')=='Play animation'
        capture='() => document.querySelector("#form").toDataURL().slice(-8000)'
        stage('grabbed motion')
        first=p.evaluate(capture)
        p.wait_for_timeout(200)
        assert p.evaluate(capture)==first
        p.click('#motion')
        p.wait_for_timeout(400)
        assert p.evaluate(capture)!=first
        p.emulate_media(reduced_motion='reduce')
        p.wait_for_selector('#motion',state='hidden')
        reduced=p.evaluate(capture)
        p.wait_for_timeout(220)
        assert p.evaluate(capture)==reduced
        assert not failures,failures
        print('Motion, reduced motion and CSP checks OK',flush=True)
        stage('close browser')
        browser.close()
if __name__=='__main__':main()
