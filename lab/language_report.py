"""Build the offline multilingual dashboard. Inputs are only counts, labels and language codes."""
import json,re
from pathlib import Path
from catalog import ROOT,INTERNAL,CURRENT

def read(f):return json.loads(Path(f).read_text('utf8'))
def build():
    quality=read(ROOT/'dataset/translation-quality.json')
    site={}
    labels={k:[t['name'],t['script'],t['tier'],t['counts'].get('train',0)] for k,t in quality['targets'].items()}
    for version,(model,folder) in INTERNAL.items():
        dest=ROOT/folder
        v=site[version]={}
        for part in ('test','exploratory'):
            result=read(dest/(part+'-languages.json'))
            assert result['version']==version
            v[part]=result['by_language']
        second=dest/'work-languages.json'
        if second.is_file():
            result=read(second)
            assert result['version']==version
            v['work']=result['by_language']
        for measure in ('multilingual','review'):
            p=dest/(measure+'.json')
            if p.exists():
                extra=read(p)
                assert extra['version']==version
                v[measure]={k.split('/')[-1]:r['all'] for k,r in extra['groups'].items() if k.startswith('language/')}
        p=dest/'external.json'
        if p.is_file():
            assert read(p)['version']==version
            v['pi']=read(p)['by_language']['parallel']
            v['indirect']=read(p)['by_language']['ipi']
        matrix=dest/'language-matrix.json'
        if matrix.is_file():
            buckets=read(matrix)
            assert buckets['version']==version and buckets['source_sha256']==read(dest/'test-languages.json')['dataset']
            v['matrix']={k:{lang:{**{key:m[key] for key in ('tp','fp','fn','f1','documents','incomplete','false_alarm_docs','clean_docs')},
                                'base':g['reference']['by_language'][lang]['f1']} for lang,m in g['actual']['by_language'].items()}
                           for k,g in buckets['styles'].items()}
        v['scores']=read(dest/'pi-metrics.json').get('multi_by_language',{})
    meta=read(ROOT/'reports-v6/orthography.json')
    cfg=dict(versions=site,target=labels,styles=meta['by_language'],aggregate=meta['total'],current=CURRENT,
             translation_count=len(labels),style_version=read(ROOT/'model-v6/config.json')['version'])
    coverage=ROOT/'dataset/vocabulary-report.json'
    if coverage.is_file():cfg['coverage']=read(coverage)['by_language']
    source=(ROOT/'lab/languages.html').read_text('utf8')
    design=(ROOT/'web/style.css').read_text('utf8')
    css=design[:design.index('header{')]
    if ':root[data-scheme=dark]' in css:
        start=css.index(':root[data-scheme=dark]')
        block=css[start:css.index('}',start)+1].replace(':root[data-scheme=dark]',':root')
        css+='\n@media(prefers-color-scheme:dark){'+block+'}\n'
    html=source.replace('/*THEME*/',css).replace('/*DATA*/',json.dumps(cfg,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<','\\u003c'))
    (ROOT/'reports/sprachen.html').write_text(html,'utf8')
    print(len(labels),'codes',len(site),'versions',len(html),'characters')
if __name__=='__main__':build()
