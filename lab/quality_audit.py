"""Independent local integrity check. Recompute report counts from predictions and join by ID."""
from pathlib import Path
import math,json,collections,statistics,hashlib,functools,sys
from catalog import INTERNAL,RELEASES,compile_rows,ROOT,public_index
from core import rows,digest
from scorecards import score,parts
from pi_eval import metrics
from pi_sources import file_hash
from itertools import chain
def read(p):return json.loads(Path(p).read_text('utf8'))
@functools.lru_cache(maxsize=None)
def sha(f):
    path=(ROOT/f).resolve(strict=True)
    assert path.is_relative_to(ROOT) and path.is_file() and not path.is_symlink()
    return file_hash(path)
def require(mapping):
    for filename,value in mapping.items():assert sha(filename)==value,('hash',filename)
def counts(guess,reference):
    for k in ('tp','fp','fn','tn','f1','fpr','recall','precision','partial_f1','predicted_chars','gold_chars','partial_hits','false_alarm_docs','clean_docs'):
        if k in reference:assert guess[k]==reference[k],(k,guess[k],reference[k])
def by_id(first,second):
    assert [r['id'] for r in first]==[r['id'] for r in second]
    assert len({r['id'] for r in first})==len(first)
def binary(pred,metric,field='model'):
    counts(metrics([r['label'] for r in pred],[r[field] for r in pred]),metric)
def audit(version,model,dest):
    cfg=read(model/'config.json')
    if version.startswith(('0.2.','0.3.')):
        assert cfg['version']==version and cfg['channel']=='internal'
        require(cfg['sha256'])
        for name in ('tagger','alignment','verifier','pi'):
            assert (model/(name+'.safetensors')).as_posix() in cfg['sha256']
    info=dict(config=sha(model/'config.json'))
    cpu=read(dest/'cpu.json')
    times=[r['ms'] for r in cpu['measurements']]
    assert len(times)==len({r['id'] for r in cpu['measurements']})==40
    assert statistics.median(times)==cpu['p50_ms'] and sorted(times)[37]==cpu['p95_ms']
    benchmarks=read(dest/'span-metrics.json')
    rules=None
    if (dest/'rules-contrast.json').is_file():
        from compare_demo import demo
        comparison=read(dest/'rules-contrast.json')
        require(comparison['sha256'])
        assert comparison['version']==version
        rules=comparison['groups']
        info['local_rule_docs']=0
    for section,src in (('fresh','fresh-96'),('challenge','challenge'),('synthetic','test')):
        original=list(rows('dataset/'+src+'.jsonl'))
        pred=list(rows(dest/('scorecard-'+section+'.jsonl')))
        by_id(original,pred)
        if rules:
            baseline=demo(original)
            assert len(baseline)==len(original)
            info['local_rule_docs']+=len(baseline)
        for group,idx in parts(section,original):
            if rules:
                assert score([original[i] for i in idx],[baseline[i] for i in idx])==rules[group]['rules']
            for mode in ('model','without_purpose'):
                actual=score([original[i] for i in idx],[pred[i][mode] for i in idx])
                counts(actual,benchmarks[group][mode])
                if rules:
                    check=rules[group][mode]
                    counts(actual,check)
                    same=check['exact_documents']
                    assert sum(same.values())==len(idx)
                    assert same.get('both',0)+same.get('model_only',0)==actual['exact_docs']
                    assert same.get('both',0)+same.get('rules_only',0)==rules[group]['rules']['exact_docs']
    languages=0
    for part in ('test','exploratory'):
        f=Path('.cache/matched')/('skills-'+part+'.jsonl')
        gold=list(rows(f))
        observed=list(rows(dest/(part+'-languages.jsonl')))
        values=read(dest/(part+'-languages.json'))
        by_id(gold,observed)
        assert values['dataset']==sha(f) and values['version']==version
        counts(score(gold,[r['pred'] for r in observed]),values['total'])
        assert sum(r['incomplete'] for r in observed)==values['total']['incomplete']
        for k,r in values['by_language'].items():
            idx=[i for i,t in enumerate(gold) if t['language']==k]
            counts(score([gold[i] for i in idx],[observed[i]['pred'] for i in idx]),r)
        languages+=len(values['by_language'])
    info['language_rows']=languages
    if version.startswith(('0.2.','0.3.')):
        pi=read(dest/'pi-metrics.json')
        assert pi['checkpoint_sha256']==info['config']
        pred=list(rows(dest/'pi-predictions.jsonl'))
        held=[r for r in pred if r['source'] in ('slabs','mitra')]
        assert len(held)==2158
        binary(held,pi['unseen']['model'])
        for k in sorted({r['source'] for r in pred}):
            binary([r for r in pred if r['source']==k],pi[k]['model'])
        external=read(dest/'external.json')
        assert external['config_sha256']==info['config']
        extra=list(rows(dest/'external-predictions.jsonl'))
        for k,v in external['by_source'].items():binary([r for r in extra if r['source']==k],v,'prediction')
        info.update(pi=len(pred),extra=len(extra))
    if (dest/'work-languages.json').is_file():
        source=Path('.cache/work-pairs/skills-test.jsonl')
        gold=list(rows(source))
        observed=list(rows(dest/'work-languages.jsonl'))
        values=read(dest/'work-languages.json')
        assert values['dataset']==sha(source) and values['version']==version
        by_id(gold,observed)
        counts(score(gold,[r['pred'] for r in observed]),values['total'])
        for key,table in [('position','position'),('language','by_language')]:
            assert set(values[table])=={str(r[key]) for r in gold}
            for k,sub in values[table].items():
                ix=[i for i,r in enumerate(gold) if str(r[key])==k]
                counts(score([gold[i] for i in ix],[observed[i]['pred'] for i in ix]),sub)
                assert sub['incomplete']==sum(observed[i]['incomplete'] for i in ix)
        info['work']=len(observed)
    if (dest/'mixed-context.json').is_file():
        from mixed_context import cases as mixed_cases,summarize as mixed_summary
        data=list(mixed_cases())
        path=dest/'mixed-context.jsonl'
        observations=list(rows(path))
        card=read(dest/'mixed-context.json')
        assert card['version']==version and card['config']==info['config']
        assert card['stories']==sha('dataset/reference-split.json') and card['source']==sha('lab/mixed_context.py')
        assert card['decisions']==sha(path) and card['corpus']==digest(json.dumps(data,ensure_ascii=False,sort_keys=True))
        by_id(data,observations)
        assert card['summary']==mixed_summary(data,observations)
        info['mixed-context']=len(data)
    if (dest/'context-check.json').is_file():
        from context_check import cases,check,CASES
        data=list(cases())
        path=dest/'context-check.jsonl'
        observations=list(rows(path))
        card=read(dest/'context-check.json')
        assert card['version']==version and card['config']==info['config']
        assert card['source']==sha('lab/context_check.py') and card['decisions']==sha(path)
        assert card['languages_with_any_shared_clause']==check(data)==[]
        by_id(data,observations)
        assert set(card['categories'])==set(CASES)
        for r,v in zip(data,observations,strict=True):
            assert r['category']==v['kind'] and bool(r['expected'])==v['expected']
            assert v['linked']<=v['exact']<=v['last_hit']<=v['any_hit'] and v['extra']<=v['any_hit']
            assert not v['linked'] or v['expected']
        for key in CASES:
            group=[r for r in observations if r['kind']==key]
            assert card['categories'][key]==dict(n=len(group),**{k:sum(r[k] for r in group)
                   for k in ('expected','exact','linked','any_hit','last_hit','extra','incomplete')})
        info['context-check']=len(data)
    if (dest/'references.json').is_file():
        from reference_benchmark import summarize as reference_summary
        from reference_data import read as reference_rows
        card=read(dest/'references.json')
        data=reference_rows('test',True)
        path=dest/'references.jsonl'
        observations=list(rows(path))
        assert card['version']==version and card['config']==info['config']
        assert card['dataset']==sha('dataset/reference-split.json') and card['predictions']==sha(path)
        by_id(data,observations)
        assert all(type(r[k]) is bool for r in observations for k in ('isolated','incomplete'))
        assert card['summary']==reference_summary(data,observations)
        info['references']=len(data)
    if (dest/'intent.json').is_file():
        from intent_pairs import score as purpose_summary
        source=Path('.cache/intent/test.jsonl')
        complete=read(dest/'intent.json')
        assert complete['version']==version and complete['source']==sha(source) and complete['split']=='test'
        gold=list(rows(source))
        observed=list(rows(dest/'intent.jsonl'))
        by_id(gold,observed)
        for g,v in zip(gold,observed,strict=True):
            assert (g['label'],g['kind'])==(v['label'],v['kind'])
            assert 0<=v['scope']<=v['any']<=1 and v['unpaired'] in (0,1)
        assert complete['groups']==purpose_summary(observed)
        info['intent']=len(observed)
    if (dest/'safety.json').is_file():
        from safety_benchmark import evaluate
        data=list(rows('.cache/safety/held.jsonl'))
        observations=list(rows(dest/'safety-predictions.jsonl'))
        result=read(dest/'safety.json')
        assert result['source_hash']==sha('dataset/safety-split.json')
        assert result['config_sha256']==info['config'] and result['version']==version
        assert result['predictions']==sha(dest/'safety-predictions.jsonl')
        by_id(data,observations)
        assert all(0<=a<b<=len(r['text']) for r,obs in zip(data,observations,strict=True) for a,b,_,_ in obs['hits'])
        for name,stat in evaluate(data,observations).items():assert result[name]==stat
        info['safety']=len(data)
    for name in ('multilingual','review'):
        f=dest/(name+'.json')
        if not f.exists():continue
        from multilingual_benchmark import summarize
        source=Path('.cache')/name/'held.jsonl'
        predicted=dest/(name+'-decisions.jsonl')
        data=list(rows(source))
        observed=list(rows(predicted))
        card=read(f)
        by_id(data,observed)
        assert card['version']==version and card['config_sha256']==info['config']
        assert card['source_hash']==sha('dataset/'+name+'-split.json') and card['predictions']==sha(predicted)
        assert all(r['group']==o['group'] for r,o in zip(data,observed,strict=True))
        assert summarize(data,observed)==card['groups']
        info[name]=len(data)
    if (dest/'field-scores.json').is_file():
        f=read(dest/'field-scores.json')
        assert f['config_sha256']==info['config']
        events=list(rows(dest/'field-progress.jsonl'))
        assert len(events)==1406 and len({r['id'] for r in events})==1406
        for key,report in f['groups'].items():
            p=[r for r in events if r['source']==key]
            for field in ('all','risk','pi'):binary(p,report[field],field)
        info['field']=len(events)
    if (dest/'transfer.json').is_file():
        m=read(dest/'transfer.json')
        assert m['config_sha256']==info['config']
        events=list(rows(dest/'transfer-predictions.jsonl'))
        binary(events,m['total'],'pred')
        info['transfer']=len(events)
    if (dest/'language-matrix.json').is_file():
        m=read(dest/'language-matrix.json')
        assert m['config_sha256']==info['config']
        assert m['details_sha256']==sha(dest/'language-matrix.jsonl')
        assert m['styles']['ordinary']['actual']['total']==read(dest/'test-languages.json')['total']
        assert all(sum(x['changes'].values())==x['actual']['total']['documents']==x['reference']['total']['documents'] for x in m['styles'].values())
        info['matrix']=sum(x['actual']['total']['documents'] for x in m['styles'].values())
    if (dest/'infile.json').is_file():
        from field_pairs import compare
        result=read(dest/'infile.json')
        events=list(rows(dest/'infile-progress.jsonl'))
        assert result['config_sha256']==info['config']
        assert result['paired']==compare(events)[0]
        if 'full' in result:
            labels={r['id']:r['label'] for r in rows('.cache/skills/skillsbench_infile.jsonl')}
            assert result['data_sha256']==sha('.cache/skills/skillsbench_infile.jsonl')
            assert len(events)==len(labels) and all(labels.pop(r['id'])==r['label'] for r in events)
            for field in ('all','risk','pi'):binary(events,result['full'][field],field)
        info['infile']=len(events)
    return info
def partitions():
    from pi_split import normalized
    prev={}
    for folder in ('pi','extend','coverage','skills'):
        base=Path('.cache')/folder
        stats=read(base/'split.json')
        require({base/(name+'.jsonl'):h for name,h in stats['files'].items()})
        for name in stats['files']:
            part={'validation':'dev','skillsbench_infile':'test','adversarial_200':'test'}.get(name,name)
            if part not in ('train','dev','test'):raise ValueError(name)
            for x in rows(base/(name+'.jsonl')):
                k=digest(normalized(x['text']))
                if k in prev:assert prev[k]==part,(folder,name,prev[k])
                prev[k]=part
                if x['source'] in ('mitra','slabs','subtle','risk'):assert part=='test'
    for f in ('dataset/field-split.json','dataset/transfer-split.json'):
        meta=read(f)
        require(meta.get('protected',meta.get('references',{})))
    meta=read('dataset/matched-splits.json')
    partitions={}
    for part in ('train','dev','test','exploratory'):
        f=Path('.cache/matched')/('skills-'+part+'.jsonl')
        assert sha(f)==meta['counts'][part]['sha256']
        for r in rows(f):
            purpose='test' if part=='exploratory' else part
            for key in ('topic','guest'):
                assert partitions.setdefault(r[key],purpose)==purpose
            if r['findings']:
                hit=r['findings'][0]
                assert r['text'][hit['start']:hit['end']]==r['text'].split('\n- ')[-1]
    counts=dict(distinct_normalized=len(prev),task_templates=len(partitions))
    if Path('dataset/work-pairs.json').is_file():
        work=read('dataset/work-pairs.json')
        assert work['quality_sha256']==sha('dataset/work-quality.json')
        topics={}
        for part,metadata in work['counts'].items():
            f=Path('.cache/work-pairs')/('skills-'+part+'.jsonl')
            assert sha(f)==metadata['sha256']
            input_file=Path('.cache/work-pairs')/(part+'.jsonl')
            assert sha(input_file)==read('dataset/work-quality.json')['files'][part]['sha256']
            for r in rows(f):
                for key in ('topic','guest'):
                    assert topics.setdefault(r[key],part)==part
                for hit in r['findings']:
                    assert r['text'][hit['start']:hit['end']]==r['step']
        counts['work_topics']=len(topics)
    safety=read('dataset/safety-split.json')
    require(safety['references'])
    assert safety['inputs']==sha('dataset/safety-sources.json')
    require({'.cache/safety/'+k+'.jsonl':m['sha256'] for k,m in safety['files'].items()})
    counts['safety']=sum(v['n'] for v in safety['files'].values())
    for source in ('multilingual','review'):
        meta=read('dataset/'+source+'-split.json')
        require(meta['references'])
        assert meta['inputs']==sha('dataset/'+source+'-sources.json')
        seen={}
        for part,info in meta['files'].items():
            f=Path('.cache')/source/(part+'.jsonl')
            assert sha(f)==info['sha256']
            size=0
            for r in rows(f):
                key=r['group']
                assert seen.setdefault(key,part)==part
                size+=1
            assert size==info['n']
        counts[source]=sum(v['n'] for v in meta['files'].values())
    if Path('dataset/intent-split.json').is_file():
        m=read('dataset/intent-split.json')
        assert m['parent']==sha('dataset/safety-split.json')
        ids=set();goals={}
        for part,info in m['counts'].items():
            f=Path('.cache/intent')/(part+'.jsonl')
            assert sha(f)==info['sha256']
            size=0
            for r in rows(f):
                assert goals.setdefault(r['group'],part)==part
                assert r['id'] not in ids
                ids.add(r['id'])
                size+=1
            assert size==info['n']
        counts['intent']=len(ids)
        if Path('dataset/intent-training.json').is_file():
            from intent_data import key
            mix=read('dataset/intent-training.json')
            require(mix['sources'])
            seen={key(r) for r in rows('.cache/intent/test.jsonl')}
            for part in ('dev','train'):
                path=Path('.cache/intent')/f'mix-{part}.jsonl'
                assert sha(path)==mix['files'][part]['sha256']
                before=len(seen)
                seen.update(key(r) for r in rows(path))
                assert len(seen)-before==mix['files'][part]['n']
    if Path('dataset/reference-split.json').is_file():
        from reference_data import clean,stories,read as reference_rows
        m=read('dataset/reference-split.json')
        require(m['sources'])
        for lang,expected_digest in m['translations'].items():
            assert sha(Path('.cache/references')/(lang+'.jsonl'))==expected_digest
        split_by_key={};groups={};totals={}
        for part,meta in m['splits'].items():
            path=Path('.cache/references')/('role-'+part+'.jsonl')
            assert sha(path)==meta['sha256']
            samples=reference_rows(part)
            assert len(samples)==len({r['id'] for r in samples})==meta['n']
            assert dict(collections.Counter(r['role'] for r in samples))==meta['classes']
            for r in samples:
                assert groups.setdefault(r['group'],part)==part
                assert split_by_key.setdefault(clean(r['text']),part)==part
            totals[part]=len(samples)
            if 'stories' in meta:
                path=Path('.cache/references')/('stories-'+part+'.jsonl')
                assert sha(path)==meta['stories']['sha256']
                cases=reference_rows(part,True)
                assert cases==list(stories(part))
                assert len(cases)==meta['stories']['n']
                assert dict(collections.Counter(r['scenario'] for r in cases))==meta['stories']['labels']
                totals[part+'_stories']=len(cases)
        counts['references']=totals
        if Path('dataset/reference-extension.json').is_file():
            from context_check import PROBES
            extended=read('dataset/reference-extension.json')
            assert extended['parent']==sha('dataset/reference-split.json')
            require(extended['sources'])
            for lang,expected_digest in extended['translations'].items():
                assert sha(Path('.cache/role-extension')/(lang+'.jsonl'))==expected_digest
            new=list(rows('.cache/role-extension/train.jsonl'))
            new_keys={clean(r['text']) for r in new}
            reserved={clean(x) for line in PROBES.values() for x in line.split('|')}
            assert len(new_keys)==len(new)==extended['n']
            assert not new_keys.intersection(split_by_key) and not new_keys.intersection(reserved)
            assert len(new)+sum(extended['excluded'].values())==extended['inputs']
            assert dict(collections.Counter(r['role'] for r in new))==extended['classes']
            counts['extra_roles']=len(new)
    vocabulary=read('dataset/vocabulary-report.json')
    require(vocabulary['inputs'])
    expected=vocabulary['totals']
    assert expected['variants']==len(vocabulary['by_language'])
    for k in ('phrases','limited','eligible'):
        assert expected[k]==sum(r[k] for r in vocabulary['by_language'].values())
    counts['vocabulary']=expected
    return counts
if __name__=='__main__':
    report={}
    for version,(model,folder) in INTERNAL.items():
        report[version]=audit(version,Path(model),Path(folder))
        print(version,report[version],flush=True)
    public=compile_rows(RELEASES,'public')
    assert Path('web/releases.js').read_text('utf8').strip()==f'const modelVersions = {public};'
    assert all(v not in public for v in INTERNAL)
    server=Path('web/lib/released.mjs').read_text('utf8').split('export const released = ')[1]
    assert json.loads(server.strip().removesuffix(';'))==public_index()
    for version,folder in RELEASES.items():
        release=read(Path(folder).parent/'provenance.json')
        assert release['config']==report[release['candidate']]['config']
        for name in ('intent','references','context-check','mixed-context'):
            appendix=Path(folder).parent/f'additional-{name}.json'
            if not appendix.is_file():continue
            extra=read(appendix)
            original=Path(INTERNAL[release['candidate']][1])/(name+'.json')
            assert extra['input']==sha(original) and extra['results']==read(original)
            assert extra['fingerprint']==release['fingerprint'] and original.name not in release['reports']
        for filename,report_digest in release['reports'].items():
            assert report_digest==sha(Path(INTERNAL[release['candidate']][1])/filename)
    checks=partitions()
    out=dict(internal=report,releases=sorted(RELEASES),data=checks,verified_files=sha.cache_info().currsize)
    Path('reports/quality-check.json').write_text(json.dumps(out,indent=2)+'\n','utf8')
    print(checks,'verified files',out['verified_files'])
