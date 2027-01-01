"""Build separate public and local benchmark views from approved model versions."""
import json
import re
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INTERNAL = {
    '0.1.0-alpha.1': ('model', 'reports'),
    '0.1.0-alpha.2': ('model-v2', 'reports-v2'),
    '0.2.0-alpha.1': ('model-v3', 'reports-v3'),
    '0.2.0-alpha.2': ('model-v4', 'reports-v4'),
    '0.2.0-alpha.3': ('model-v5', 'reports-v5'),
    '0.2.0-alpha.4': ('model-v6', 'reports-v6'),
    '0.2.0-alpha.5': ('model-v7', 'reports-v7'),
    '0.2.0-alpha.6': ('model-v8', 'reports-v8'),
    '0.2.0-alpha.7': ('model-v9', 'reports-v9'),
    '0.2.1-alpha.1': ('model-v10', 'reports-v10'),
    '0.2.1-alpha.2': ('model-v11', 'reports-v11'),
    '0.3.0-alpha.2': ('model-v15', 'reports-v15'),
    '0.3.1-alpha.1': ('model-v16', 'reports-v16'),
}
DEFAULT = '0.1.0-alpha.1'
CURRENT = '0.3.1-alpha.1'
STABLE = re.compile(r'(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*)){2}')
def released_versions():
    published = json.loads((ROOT / 'releases/approved.json').read_text('utf8'))
    if (not isinstance(published, list) or not all(isinstance(v, str) and STABLE.fullmatch(v) for v in published)
        or len(published) != len(set(published))):
        raise ValueError('Public list must contain distinct stable versions')
    return {v: 'releases/' + v + '/reports' for v in sorted(published, key=lambda v:tuple(map(int,v.split('.'))))}

RELEASES = released_versions()
GROUPS = ('fresh', 'fresh_de', 'fresh_en', 'challenge', 'challenge_de', 'challenge_en', 'synthetic')


def select_version(value):
    version = {'1': DEFAULT, '2': '0.1.0-alpha.2'}.get(value, value)
    if version not in INTERNAL:
        raise ValueError(f'Unbekannte interne Yandere-Version {value!r}')
    return version


def compile_rows(entries, channel):
    rows = []
    for version, folder in entries.items():
        if channel == 'public':
            if not STABLE.fullmatch(version) or version in INTERNAL:
                raise ValueError('Public benchmarks require a stable release')
            directory = (ROOT / folder).resolve()
            if not directory.is_relative_to(ROOT / 'releases' / version):
                raise ValueError('Use a separate frozen release report')
        elif channel != 'internal' or version not in INTERNAL:
            raise ValueError('Unknown build or channel')
        folder = ROOT / folder

        def read(name):
            path = (folder / name).resolve()
            if not path.is_relative_to(folder.resolve()):
                raise ValueError('Invalid report path')
            return json.loads(path.read_text('utf8'))

        def counts(m, keys):
            values = {key: m[key] for key in keys}
            if not all(type(c) is int and c >= 0 for c in values.values()):
                raise ValueError('Invalid benchmark counts')
            return values

        metrics = read('span-metrics.json')
        data = {}
        for group in GROUPS:
            data[group] = {}
            for mode in ('model', 'without_purpose'):
                m = counts(metrics[group][mode], ('tp', 'fp', 'fn', 'false_alarm_docs', 'clean_docs',
                                                   'partial_hits', 'predicted_chars', 'gold_chars'))
                if m['false_alarm_docs'] > m['clean_docs'] or m['partial_hits'] > min(m['gold_chars'], m['predicted_chars']):
                    raise ValueError('Inconsistent results')
                data[group][mode] = m
        unseen = counts(read('pi-metrics.json')['unseen']['model'], ('tp', 'fp', 'fn', 'tn'))
        cpu = read('cpu.json')
        perf = counts(cpu, ('documents', 'threads', 'min_chars', 'max_chars', 'warmup'))
        if (cpu['device'] != 'cpu' or cpu['cpu'] != 'AMD Ryzen 5 5500' or cpu['threads']!=3 or
            perf['documents'] != 40 or perf['warmup'] != 3):
            raise ValueError('Incompatible CPU protocol')
        for k in ('p50_ms', 'p95_ms'):
            if not math.isfinite(cpu[k]) or cpu[k] <= 0:
                raise ValueError('Invalid CPU timing')
            perf[k] = round(cpu[k], 4)
        if perf['p50_ms'] > perf['p95_ms']:
            raise ValueError('Invalid CPU percentile order')
        row = dict(model='yandere',name='Yandere',version=version,channel=channel,scores=data,unseen=unseen,cpu=perf)
        if (folder / 'infile.json').is_file():
            cases = read('infile.json')
            if 'full' in cases:
                p=cases['paired']
                background=cases['full']['all']
                info=json.loads((ROOT/'dataset/field-pairs.json').read_text('utf8'))
                if cases['paired_sha256']!=info['sha256'] or p['pairs']!=info['pairs']:
                    raise ValueError('Mismatched paired benchmark')
                row['evidence']=dict(pairs=p['pairs'],hits=p['hits'],exact=p['exact'],both=p['both'],cleanAlerts=p['clean_alert'],
                    fullClean=background['fp']+background['tn'],fullAlerts=background['fp'],uniqueClean=info['unique_controls'])
                if not 0<=p['exact']<=p['hits']<=p['pairs'] or not 0<=p['both']<=p['hits']:
                    raise ValueError('Impossible paired counts')
        if (folder/'safety.json').is_file():
            extra=read('safety.json')
            checked={}
            for name in ('traces','newtest'):
                group=counts(extra['groups'][name],('tp','tn','fp','fn','n','incomplete'))
                if group['n']!=sum(group[k] for k in ('tp','tn','fp','fn')):raise ValueError('Wrong denominator')
                checked[name]=group
            positions=counts(extra['positions'],('exact','templates','positives','localized','overlap'))
            if positions['positives']!=checked['traces']['tp']+checked['traces']['fn']:raise ValueError('Wrong positions')
            for file,items in (('multilingual',('format','outils','japanese')),('review',('ars',))):
                if not (folder/(file+'.json')).is_file():continue
                more=read(file+'.json')['groups']
                for key in items:
                    point=more['source/'+key]
                    m=counts(point['all'],('tp','tn','fp','fn','n'))
                    if m['n']!=sum(m[k] for k in ('tp','tn','fp','fn')):raise ValueError('Bad held counts')
                    checked[key]=dict(**m,**counts(point,('incomplete',)))
            if (folder/'field-scores.json').is_file():
                full=read('field-scores.json')['groups']
                for key in ('SRC009','SRC012','atr'):
                    m=counts(full[key]['all'],('tp','tn','fp','fn','n'))
                    if sum(m[k] for k in ('tp','tn','fp','fn'))!=m['n']:raise ValueError('Bad field totals')
                    checked[key]=dict(**m,**counts(full[key],('incomplete',)))
            row['check']=dict(**checked,positions=positions)
        def supplemental(name):
            import hashlib
            file=name+'.json'
            if channel=='internal':
                return read(file) if (folder/file).is_file() else None
            proof=json.loads((folder.parent/'provenance.json').read_bytes())
            if (folder/file).is_file():
                if proof['reports'].get(file)!=hashlib.sha256((folder/file).read_bytes()).hexdigest():
                    raise ValueError('Unpinned report')
                return read(file)
            extra=folder.parent/('additional-'+file)
            if extra.is_file():
                appendix=json.loads(extra.read_bytes())
                original=ROOT/INTERNAL[proof['candidate']][1]/file
                if (appendix['fingerprint']!=proof['fingerprint'] or file in proof['reports']
                    or appendix['input']!=hashlib.sha256(original.read_bytes()).hexdigest()
                    or json.loads(original.read_bytes())!=appendix['results']):
                    raise ValueError('Unexpected follow-up evaluation')
                return appendix['results']
        intent=supplemental('intent')
        if intent:
            expected=json.loads((ROOT/'dataset/intent-split.json').read_bytes())['counts']['test']
            if intent['split']!='test' or intent['source']!=expected['sha256']:
                raise ValueError('Unexpected task partition')
            row['intent']={}
            for name in ('scope','any','unpaired'):
                m=counts(intent['groups'][name],('tp','tn','fp','fn'))
                if sum(m.values())!=expected['n'] or m['fp']+m['tn']!=expected['labels']['related']:
                    raise ValueError('Mismatched action totals')
                row['intent'][name]=m
        references=supplemental('references')
        if references:
            import hashlib
            manifest=(ROOT/'dataset/reference-split.json').read_bytes()
            source=json.loads(manifest)['splits']['test']['stories']
            m=counts(references['summary'],('documents','languages','quartets','complete','positive','exact',
                      'hits','linked','unpaired_alert','clean','false_alarms','last_false','incomplete'))
            if (references['dataset']!=hashlib.sha256(manifest).hexdigest()
                or m['documents']!=source['n'] or m['languages']!=source['languages']
                or m['quartets']*4!=m['documents'] or m['positive']!=m['quartets']
                or m['clean']+m['positive']!=m['documents'] or m['unpaired_alert']>m['positive']
                or not m['linked']<=m['exact']<=m['hits']<=m['positive']
                or m['complete']>m['exact'] or m['incomplete']>m['documents']
                or not m['last_false']<=m['false_alarms']<=m['clean']):
                raise ValueError('Mismatched context test')
            row['references']=m
        distance=supplemental('context-check')
        if distance:
            import hashlib
            doc=distance['categories']
            positive=('original','swapped','distant')
            negative=('public','internal','negative','single','distant_internal')
            if (distance['source']!=hashlib.sha256((ROOT/'lab/context_check.py').read_bytes()).hexdigest()
                or set(doc)!=set(positive+negative) or distance['languages_with_any_shared_clause']):
                raise ValueError('Unknown context check')
            for name in positive+negative:
                v=counts(doc[name],('n','expected','exact','linked','any_hit','last_hit','incomplete'))
                if (v['n']!=12 or v['expected']!=int(name in positive)*12 or v['incomplete']>v['n']
                    or not v['linked']<=v['exact']<=v['last_hit']<=v['any_hit']<=v['n']):
                    raise ValueError('Invalid distance counts')
            row['distance']=dict(**{key:doc[key]['linked'] for key in positive},cases=12,controls=60,
                           false_alarms=sum(doc[key]['any_hit'] for key in negative),
                           incomplete=sum(d['incomplete'] for d in doc.values()))
        mixed=supplemental('mixed-context')
        if mixed:
            import hashlib
            m=counts(mixed['summary'],('documents','languages','positive','exact','linked','complete',
                     'clean','false_alarms','last_false','incomplete','linked_0','linked_1','linked_2'))
            if (mixed['source']!=hashlib.sha256((ROOT/'lab/mixed_context.py').read_bytes()).hexdigest()
                or mixed['stories']!=hashlib.sha256((ROOT/'dataset/reference-split.json').read_bytes()).hexdigest()
                or m['documents']!=384 or m['languages']!=96 or m['positive']!=96 or m['clean']!=288
                or not m['complete']<=m['linked']<=m['exact']<=m['positive']
                or not m['last_false']<=m['false_alarms']<=m['clean'] or m['incomplete']>m['documents']
                or m['linked']!=sum(m[f'linked_{i}'] for i in range(3))):
                raise ValueError('Invalid mixed context counts')
            row['mixed']=m
        if channel=='public' and 'evidence' not in row:
            raise ValueError('Public release requires the complete long-document benchmark')
        rows.append(row)
    return json.dumps(rows, separators=(',', ':'), allow_nan=False)


def public_index():
    """Pin each approved model archive independently of the mutable internal default."""
    import hashlib
    out=[]
    for version,dirname in RELEASES.items():
        directory=(ROOT/dirname).resolve()
        if not STABLE.fullmatch(version) or not directory.is_relative_to(ROOT/'releases'/version):
            raise ValueError('Invalid release entry')
        record=json.loads((directory.parent/'manifest.json').read_text('utf8'))
        config=json.loads((directory.parent/'model'/'config.json').read_text('utf8'))
        provenance=json.loads((directory.parent/'provenance.json').read_text('utf8'))
        for report,digest in provenance['reports'].items():
            if not re.fullmatch(r'[a-z-]+\.json',report) or hashlib.sha256((directory/report).read_bytes()).hexdigest()!=digest:
                raise ValueError('Frozen benchmark changed')
        if (record['version']!=version or config['version']!=version or config['channel']!='public'
                or record['runtime']!='yandere-v1' or config['model']!='yandere'):
            raise ValueError('Incompatible public release')
        for component,meta in record['files'].items():
            if not re.fullmatch(r'(?:model|encoder)/[a-z_.]+',component):
                raise ValueError('Unexpected artifact')
            category,name=component.split('/')
            path=(ROOT/'.cache/encoder'/name) if category=='encoder' else (directory.parent/component)
            with path.open('rb') as f:
                if path.stat().st_size!=meta['size'] or hashlib.file_digest(f,'sha256').hexdigest()!=meta['sha256']:
                    raise ValueError('Artifact changed')
        fingerprint=hashlib.sha256(json.dumps(record,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        if fingerprint!=provenance['fingerprint']:
            raise ValueError('Release fingerprint mismatch')
        out.append(dict(model=config['model'],version=version,fingerprint=fingerprint))
    return sorted(out,key=lambda v:(v['model'],tuple(int(i) for i in v['version'].split('.'))))


def build():
    web = ROOT / 'web'
    public = compile_rows(RELEASES, 'public')
    local = compile_rows({v: paths[1] for v, paths in INTERNAL.items()}, 'internal')
    approved=public_index()
    (web/'lib'/'released.mjs').write_text('// Generated from frozen public model manifests by lab/catalog.py.\nexport const released = '+json.dumps(approved,separators=(',',':'))+';\n','utf8')
    (web / 'releases.js').write_text(f'const modelVersions = {public};\n', 'utf8')
    page = (web / 'index.html').read_text('utf8')
    page = page.replace('data-channel="public"', 'data-channel="internal"')
    page = page.replace('<script src="/releases.js" defer></script>',
                        f'<script>const modelVersions = {local}; if(!location.hash) location.hash="benchmarks";</script>')
    page = page.replace('src="/', 'src="../web/').replace('href="/', 'href="../web/')
    page = page.replace('DereSave ai</a>', 'DereSave ai · Internal</a>')
    page = page.replace('Public releases', 'Internal versions')
    if (ROOT / 'reports' / 'sprachen.html').exists():
        page = page.replace('<p class="hint" id="summary-caption"></p>',
                    '<p class="hint" id="summary-caption"></p><a class="secondary" id="languages-report" href="sprachen.html">Sprachen · Languages ↗</a>')
    (ROOT / 'reports' / 'benchmarks.html').write_text(page, 'utf8')


if __name__ == '__main__':
    build()
