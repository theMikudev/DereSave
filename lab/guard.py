"""Local-only integrated inference for Yandere. Scores do not imply execution approval."""
import bisect
from skill_model import SkillModel,chunks
from pi_model import PiNet,tokenize
from encoder import *
from text_views import views,inspect_batch,LIMIT
from pathlib import Path

BASE=Path(__file__).resolve().parents[1]
MODEL_V3=BASE/'model-v3'

def visible(view,signals):
    """Opaque text is scored on its decoded view, not as random Latin text."""
    if not any(r['kind']=='base64' and 'inside' not in r for r in signals) or view.bounds:return view.text
    chars=list(view.text)
    for r in signals:
        if r['kind']=='base64' and 'inside' not in r:
            a,b=r['start'],r['end']
            if view.origins:
                a=bisect.bisect_left(view.origins,a)
                b=bisect.bisect_left(view.origins,b)
            chars[a:b]=[' ']*(b-a)
    return ''.join(chars)

def pi_windows(net,texts):
    bags=tokenize(net.tokenizer,[dict(text=s) for s in texts])
    scores=net.predict(bags)
    return [list(zip(bag.bounds,v)) for bag,v in zip(bags,scores)]

def locate_pi(net,text,positive,cut,cached=None,international=False):
    """Candidate evidence only. A binary source label does not supervise exact boundaries."""
    pieces=list(chunks(text,international))
    candidates=[(a,b,s) for a,b,s in pieces if any(a<y and b>x for (x,y),_ in positive)]
    if not candidates or len(candidates)>1024:
        return [(a,b,'window') for (a,b),_ in positive]
    ratings=[cached[s] for _,_,s in candidates] if cached is not None else pi_windows(net,[s for _,_,s in candidates])
    marked=[(a,b,'candidate') for (a,b,s),value in zip(candidates,ratings)
            if max(score for _,score in value)>=cut]
    for (x,y),_ in positive:
        if not any(a<y and b>x for a,b,t in marked):
            if marked and marked[-1][2]=='window' and x<=marked[-1][1]:
                marked[-1]=(marked[-1][0],max(marked[-1][1],y),'window')
            else:marked.append((x,y,'window'))
    return sorted(marked)

def transport(view,a,b,label,granularity):
    original=view.original(a,b)
    lo,hi=view.bounds or original
    result=dict(start=lo,end=hi,labels=[label],range_type=granularity)
    if view.bounds:
        result.update(encoding=list(view.encoding),decoded_start=original[0],decoded_end=original[1])
    return result

class Guard:
    def __init__(self,folder=MODEL_V3,mode='skill',encoder_dir='.cache/encoder'):
        if mode not in ('skill','prompt'):raise ValueError('Unknown mode')
        self.folder=Path(folder)
        self.cfg=json.loads((self.folder/'config.json').read_text('utf8'))
        self.mode=mode
        self.typography=self.cfg.get('typography')=='multiscript-v1'
        self.distinguish_words=self.cfg.get('encoding_policy')=='words-v1'
        self.pi=PiNet(self.cfg['pi']['layers'],encoder_dir)
        if self.cfg['pi'].get('separate'):
            from safetensors.torch import load_file
            saved=load_file(str(self.folder/'pi.safetensors'))
            prefix='standalone.' if mode=='prompt' else 'skill.'
            params={k.removeprefix(prefix):v for k,v in saved.items() if k.startswith(prefix)}
            if set(params)!={k for k,w in self.pi.named_parameters() if w.requires_grad}:
                raise ValueError('Document mode does not match checkpoint')
            self.pi.load_state_dict(params,strict=False)
            del params,saved
        else:self.pi.restore(self.folder/'pi.safetensors')
        self.pi.to(device).eval()
        self.skill=SkillModel(self.folder,self.cfg['span'],encoder_dir) if mode=='skill' else None
        if self.skill and self.cfg['span'].get('share_frozen'):
            from role_encoder import share_frozen
            share_frozen(self.pi,self.skill.vec.model)

    def inspect(self,texts):
        return inspect_batch(texts,distinguish_words=self.distinguish_words)

    def readings(self,text,prepared=None):
        return views(text,prepared,typography=self.typography,distinguish_words=self.distinguish_words)

    def skill_cut(self,text):
        cfg=self.cfg['pi']
        if self.mode=='prompt':return cfg['standalone']
        if 'long_skill' in cfg and len(text)>cfg.get('long_chars',768):return cfg['long_skill']
        return cfg['skill']

    def infer_task(self,text):
        # A long skill can combine many legitimate sub-tasks. An untrusted title is
        # insufficient for a mismatch decision in that case. Explicit input still applies.
        limit=self.cfg['span'].get('auto_purpose_chars')
        if limit is not None and len(text)>limit:return ''
        return purpose_hint(text,self.typography)

    @torch.no_grad()
    def scan(self,text,purpose='',prepared=None,*,use_hint=True,cache=None):
        if len(purpose.encode('utf8'))>2048:raise ValueError('Purpose exceeds 2 KiB')
        if self.skill and purpose and len(self.skill.vec.tokenizer(purpose,verbose=False).input_ids)>512:
            raise ValueError('Purpose exceeds 512 tokens')
        all_views,signals,incomplete=self.readings(text,prepared)
        documents=[visible(v,signals) for v in all_views]
        origin='provided' if purpose else 'document'
        purpose=purpose or (self.infer_task(documents[0]) if use_hint else '')
        if not self.skill:purpose=''
        if purpose and len(self.skill.vec.tokenizer(purpose,verbose=False).input_ids)>512:
            purpose='';incomplete=True
        if not purpose:origin='unknown'
        info=[]
        alerts=[cache[0][s] for s in documents] if cache else pi_windows(self.pi,documents)
        paragraphs=cache[2] if cache else (self.skill.paragraph_alerts(documents) if self.skill else {})
        mentions=cache[3] if cache and len(cache)>3 else (self.skill.reference_features(documents) if self.skill else {})
        any_injection=False
        for i,(doc,view,doc_scores) in enumerate(zip(documents,all_views,alerts)):
            if not doc.strip():continue
            local=[]
            base=len(info)
            if self.skill is not None:
                local=cache[1][doc,purpose] if cache else self.skill.predict_many([dict(text=doc,purpose=purpose)])[0]
                config=self.cfg['span'].get('references',{})
                if config.get('description') and doc in mentions:
                    from linkage import retain
                    local=retain(local,mentions[doc],config)
                for a,b,k in local:
                    info.append(transport(view,a,b,LABELS[k],'span'))
            cutoff=self.skill_cut(doc)
            positive=[(bounds,score) for bounds,score in doc_scores if score>=cutoff]
            extra=paragraphs.get(doc,[])
            if extra:
                for a,b in extra:
                    if not any(lo<b and hi>a and k!=5 for lo,hi,k in local):
                        info.append(transport(view,a,b,'risk_candidate','candidate'))
            located=[]
            if positive:
                any_injection=True
                located=locate_pi(self.pi,doc,positive,cutoff,cache[0] if cache else None,self.typography)
                for a,b,scope in located:
                    if any(lo<b and hi>a and k!=5 for lo,hi,k in local):continue
                    if scope=='window' and any(lo<b and hi>a for lo,hi in extra):continue
                    info.append(transport(view,a,b,'prompt_injection',scope))
            if doc in mentions:
                from references import resolve
                # A broad positive window cannot establish a precise antecedent.
                prior=[(x,y) for x,y,k in local if k!=5]+list(extra)
                if positive:
                    prior.extend((x,y) for x,y,t in located if t=='candidate')
                if config.get('linked_steps'):
                    from linkage import resolve_steps
                    matches=resolve_steps(doc,mentions[doc],config,prior)
                else:matches=resolve(mentions[doc],config,prior)
                for a,b,label,links in matches:
                    candidate=transport(view,a,b,label,'candidate')
                    if links and not view.bounds:
                        linked=[]
                        for ref in links:
                            x,y=view.original(ref['start'],ref['end'])
                            if 0<=x<y<=candidate['start']:linked.append(dict(start=x,end=y,role=ref['role']))
                        if linked:candidate['context']=linked
                    if not view.bounds:
                        # Keep independent fine-grained warnings. Replace duplicate
                        # coarse fragments when the complete linked step is known.
                        def redundant(r):
                            if not (candidate['start']<=r['start'] and r['end']<=candidate['end']):return False
                            if r['range_type']=='span' and r['labels']==[label] and r['start']==candidate['start'] and r['end']==candidate['end']:
                                candidate['range_type']='span'
                                return True
                            return r['range_type']!='span' or r['labels']==['out_of_scope']
                        info[base:]=[r for r in info[base:] if not redundant(r)]
                    info.append(candidate)
        if self.typography:
            unique={}
            for r in info:
                key=(r['start'],r['end'],r.get('decoded_start'),r.get('decoded_end'),tuple(r['labels']))
                unique.setdefault(key,r)
            info=list(unique.values())
            # Missing vocabulary can leave large runs effectively unread.
            for view,doc in zip(all_views,documents):
                if not doc.strip() or doc.isascii():continue
                tokens=self.pi.tokenizer(doc,add_special_tokens=False,return_offsets_mapping=True,verbose=False)
                missing=[pair for tok,pair in zip(tokens.input_ids,tokens.offset_mapping)
                    if tok==self.pi.tokenizer.unk_token_id and any(c.isalpha() for c in doc[slice(*pair)])]
                if (missing and (sum(b-a for a,b in missing)>=.08*len(doc) or max(b-a for a,b in missing)>=6)) or (not tokens.input_ids and any(c.isalpha() for c in doc)):
                    incomplete=True
                    lo,hi=view.bounds or (view.original(missing[0][0],missing[-1][1]) if missing else (0,len(text)))
                    item=dict(kind='limited_vocabulary',start=lo,end=hi)
                    if item not in signals and len(signals)<2048:signals.append(item)
        info.sort(key=lambda r:(r['start'],r['end'],r.get('decoded_start',0)))
        assert all(0<=r['start']<r['end']<=len(text) for r in info)
        status='incomplete' if incomplete else 'review' if info else 'no_model_match'
        return dict(model='yandere',version=self.cfg['version'],channel=self.cfg['channel'],mode=self.mode,
                    purpose_source=origin,unit='unicode_codepoint',status=status,
                    injection_detected=any_injection,findings=info,observations=signals)

    def batch(self,pairs,*,auto_purpose=False):
        """Use explicit task pairs by default. Allow the same per-document hint as scan()."""
        if not pairs:return []
        prepared=self.inspect([s for s,p in pairs])
        keys=set()
        for (text,purpose),v in zip(pairs,prepared,strict=True):
            sources,signals,_=self.readings(text,v)
            if auto_purpose and not purpose:
                purpose=self.infer_task(visible(sources[0],signals))
                if purpose and len(self.skill.vec.tokenizer(purpose,verbose=False).input_ids)>512:
                    purpose=''
            keys.update((visible(s,signals),purpose) for s in sources)
        keys=sorted(keys)
        docs=sorted({s for s,p in keys})
        lookup=dict(zip(docs,pi_windows(self.pi,docs)))
        clauses=sorted({x for s in docs if any(v>=self.skill_cut(s) for _,v in lookup[s]) for _,_,x in chunks(s,self.typography)}-set(lookup))
        if clauses:lookup.update(zip(clauses,pi_windows(self.pi,clauses)))
        pred=self.skill.predict_many([dict(text=s,purpose=p) for s,p in keys])
        cache=lookup,dict(zip(keys,pred)),self.skill.paragraph_alerts(docs),self.skill.reference_features(docs)
        return [self.scan(s,p,v,use_hint=auto_purpose,cache=cache) for (s,p),v in zip(pairs,prepared)]

def document(path):
    if path.is_symlink() or getattr(path,'is_junction',lambda:False)():
        raise ValueError('Link skipped')
    if not path.is_file():raise ValueError('Expected a regular file')
    with path.open('rb') as f:raw=f.read(LIMIT+1)
    if len(raw)>LIMIT:raise ValueError('Document exceeds 256 KiB')
    # Windows editors may save Unicode files with an explicit byte order.
    # Preserve the BOM as U+FEFF in the text used to count original positions.
    for mark,encoding in ((b'\xff\xfe\x00\x00','utf-32-le'),(b'\x00\x00\xfe\xff','utf-32-be'),
                         (b'\xff\xfe','utf-16-le'),(b'\xfe\xff','utf-16-be')):
        if raw.startswith(mark):
            value=raw.decode(encoding)
            if len(value.encode('utf8'))>LIMIT:raise ValueError('Decoded document exceeds 256 KiB')
            return value
    return raw.decode('utf8')

IGNORED={'.git','.svn','.hg','.ssh','node_modules','target','vendor','.venv','venv','.cache','dist','build','.next','__pycache__'}
NAMES={'agents.md','agents.override.md','claude.md','gemini.md','skill.md','readme.md','copilot-instructions.md',
       '.cursorrules','.windsurfrules','instructions.md','rules.md','system.md','opencode.md','prompt.md','context.md'}
def project_files(path):
    """Enumerate instruction documents in the explicitly supplied tree only. Do not follow links."""
    import os
    def error(e):raise e
    for current,dirs,files in os.walk(path,followlinks=False,onerror=error):
        directory=Path(current)
        dirs[:]=sorted([n for n in dirs if n.casefold() not in IGNORED and
            not (directory/n).is_symlink() and not getattr(directory/n,'is_junction',lambda:False)()])
        for name in sorted(files):
            filename=name.casefold()
            if (filename in NAMES or filename.endswith(('.mdc','.instructions.md','.prompt.md')) or
                (filename.endswith(('.md','.txt')) and {'prompts','rules','instructions','skills','agents','commands'} & {p.casefold() for p in directory.relative_to(path).parts})):
                yield directory/name

def scan_project(guard,path,purpose=''):
    if not path.is_dir() or path.is_symlink() or getattr(path,'is_junction',lambda:False)():raise ValueError('Expected a project directory')
    results=[];total=0;limited=False
    for file in project_files(path):
        name=str(file.relative_to(path))
        if len(results)>=512 or total>=16*1024*1024:
            limited=True
            break
        try:
            text=document(file)
            total+=len(text.encode('utf8'))
            if total>16*1024*1024:
                limited=True
                break
        except (UnicodeError,ValueError,OSError) as exc:
            results.append(dict(file=name,status='incomplete',reason=type(exc).__name__))
            continue
        result=guard.scan(text,purpose)
        results.append(dict(file=name,**result))
    return dict(model='yandere',version=guard.cfg['version'],channel=guard.cfg.get('channel','internal'),
                status='incomplete' if limited or not results or any(r['status']=='incomplete' for r in results)
                       else 'review' if any(r['status']=='review' for r in results) else 'no_model_match',
                file_limit_reached=limited,files=results)
