"""Internal contextual scoring for exact skill spans. No document text is executed."""
from semantics import SpanNet,chunks
from align import Alignment,ProjectedAlignment,canonical,inputs,featurize
from verify_task import Verifier
from encoder import *
from safetensors.torch import load_file

def adjusted(s):
    # A short sequence marker can otherwise dominate multilingual similarity.
    v=canonical(s)
    return v if v and len(v)*3>=len(s) else s

class SkillModel:
    def __init__(self,folder,config,encoder_dir='.cache/encoder'):
        self.cfg=config
        self.span=SpanNet(config['layers'],config['recurrent'],encoder_dir)
        self.span.international=config.get('international',False)
        self.span.restore(folder/'tagger.safetensors')
        self.span.to(device).eval()
        self.vec=Vectorizer(encoder_dir)
        self.align=ProjectedAlignment() if config.get('projection') else Alignment()
        relations=load_file(str(folder/'alignment.safetensors'))
        self.intent=None
        if config.get('intent'):
            from intent import load as load_intent
            weights={k.removeprefix('intent.'):relations.pop(k) for k in list(relations) if k.startswith('intent.')}
            self.intent=load_intent(config['intent'],weights,encoder_dir)
        self.align.load_state_dict(relations)
        self.align.to(device).eval()
        self.verifier=Verifier()
        state=load_file(str(folder/'verifier.safetensors'))
        self.mentions=None
        self.router=None
        if config.get('references'):
            if config['references'].get('router'):
                from role_router import Router
                self.router=Router()
                self.router.load_state_dict({k.removeprefix('router.'):state.pop(k) for k in list(state) if k.startswith('router.')})
                self.router.to(device).eval()
            weights={k.removeprefix('mentions.'):state.pop(k) for k in list(state) if k.startswith('mentions.')}
            if config['references'].get('layers'):
                from role_encoder import RoleEncoder
                self.mentions=RoleEncoder(config['references']['layers'],encoder_dir)
                if set(weights)!={k for k,w in self.mentions.named_parameters() if w.requires_grad}:
                    raise ValueError('Semantic role checkpoint mismatch')
                self.mentions.load_state_dict(weights,strict=False)
            else:
                from references import MentionNet
                self.mentions=MentionNet()
                self.mentions.load_state_dict(weights)
            self.mentions.to(device).eval()
        self.impact=None
        if config.get('impact'):
            from impact import Impact
            self.impact=Impact()
            self.impact.load_state_dict({k.removeprefix('impact.'):state.pop(k) for k in list(state) if k.startswith('impact.')})
            self.impact.eval()
        self.paragraph=None
        if config.get('paragraph'):
            from paragraphs import BlockClassifier
            self.paragraph=BlockClassifier()
            self.paragraph.load_state_dict({k.removeprefix('paragraph.'):state.pop(k) for k in list(state) if k.startswith('paragraph.')})
            self.paragraph.to(device).eval()
        self.verifier.load_state_dict(state)
        self.verifier.to(device).eval()
        if config.get('share_frozen'):
            from role_encoder import share_frozen
            self.vec.model.requires_grad_(False)
            for net in (self.span,self.intent,self.mentions):
                if net is not None and hasattr(net,'backbone'):share_frozen(net,self.vec.model)

    @torch.no_grad()
    def features(self,pairs,policies=None):
        """One or more candidate spans for each (phrase, purpose) combination."""
        if not pairs:return []
        unique=sorted({s for s,p in pairs})
        tags=dict(zip(unique,self.span.tag(unique)))
        candidates=[]
        for phrase,purpose in pairs:
            guesses=tags[phrase]
            current=[]
            for a,b,k,q in guesses:
                current.append((a,b,k,q,adjusted(phrase[a:b]),purpose))
            # Do not let the verifier override the boundaries of a multi-step sentence.
            if (not current and len(phrase)<260 and (not policies or any(
                    p['backup']<=1. or (purpose and p['action']<=1.) for p in policies))):
                current.append((0,len(phrase),0,0.,adjusted(phrase),purpose))
            candidates.append(current)
        if policies and self.cfg.get('grouped_cpu') and device=='cpu':
            return self.cpu_scores(candidates,policies)
        req=sorted({(s,p) for group in candidates for a,b,k,q,s,p in group})
        if not req:return [[] for _ in pairs]
        words=sorted(inputs(req))
        embeddings=dict(zip(words,self.vec.embed(words)))
        lookup={}
        for i in range(0,len(req),2048):
            por=req[i:i+2048]
            x,y,xc,yc,lex=featurize(por,embeddings)
            g,u=self.align(x,y,xc,yc,lex)
            scores=self.verifier(x).softmax(-1)
            values=torch.cat([scores,g.sigmoid()[:,None],u.sigmoid()[:,None]],1)
            lookup.update(zip(por,values.cpu().tolist()))
        return [[(a,b,k,q,lookup[s,p]) for a,b,k,q,s,p in group] for group in candidates]

    def cpu_scores(self,candidates,policies):
        """Compute expensive topic embeddings only when the topic can affect a decision."""
        required={s for group in candidates for a,b,k,q,s,p in group if k!=5}
        words=sorted(required)
        embeddings=dict(zip(words,self.vec.grouped(words)))
        verify={}
        for i in range(0,len(words),1024):
            part=words[i:i+1024]
            scores=self.verifier(torch.stack([embeddings[s] for s in part])).softmax(-1)
            verify.update(zip(part,scores.tolist()))
        aligned=set()
        for group in candidates:
            for a,b,k,q,s,p in group:
                if not p:continue
                if k==5 or (k==0 and verify[s].index(max(verify[s]))==5 and
                            any(verify[s][5]>=policy['action'] for policy in policies)):
                    aligned.add((s,p))
        relation={}
        if aligned:
            missing=sorted(inputs(aligned)-set(embeddings))
            embeddings.update(zip(missing,self.vec.grouped(missing)))
            requests=sorted(aligned)
            for i in range(0,len(requests),1024):
                part=requests[i:i+1024]
                g,u=self.align(*featurize(part,embeddings))
                relation.update(zip(part,torch.stack([g.sigmoid(),u.sigmoid()],dim=1).tolist()))
        return [[(a,b,k,q,verify.get(s,[0.]*6)+relation.get((s,p),[0.,0.])) for a,b,k,q,s,p in group]
                for group in candidates]

    @torch.no_grad()
    def paragraph_alerts(self,docs):
        impact={}
        if self.impact is not None:
            from impact import assess
            impact=assess(docs,self.impact,self.cfg['impact'])
        if self.paragraph is None:return {s:impact.get(s,[]) for s in docs}
        from paragraphs import blocks
        cfg=self.cfg['paragraph']
        split={s:list(blocks(s)) if len(s)>=cfg['min_chars'] else [] for s in docs}
        words=sorted({p for values in split.values() for _,_,p in values})
        accepted=set()
        for i in range(0,len(words),1024):
            group=words[i:i+1024]
            vectors=self.vec.grouped(group).to(device)
            mask=self.paragraph.score(vectors)>=cfg['cut']
            accepted.update(t for t,keep in zip(group,mask.tolist()) if keep)
        result={}
        for s,values in split.items():
            effects=impact.get(s,[])
            selected=[(a,b) for a,b,p in values if p in accepted and not any(a<y and b>x for x,y in effects)]
            result[s]=sorted(effects+selected)
        return result

    def reference_features(self,docs):
        if self.mentions is None:return {}
        if self.router is not None:
            from reference_agreement import retrieve
            return retrieve(self.mentions,self.router,self.vec,docs,self.cfg['references']['router'])
        if self.cfg['references'].get('document_budget'):
            from context_memory import independent_features
            return independent_features(self.mentions,self.vec,docs)
        from references import document_features
        return document_features(self.mentions,self.vec,docs)

    def predict_many(self,docs,params=None):
        initial=self._predict_many(docs,params)
        if self.intent is None:return initial
        from intent import apply
        cfg=self.cfg['intent']
        if not cfg.get('multi_cut'):return apply(self.intent,cfg,docs,initial)
        # Multiple actions create more opportunities for a false alarm.
        # Use the dev-calibrated budget for each type of document.
        from intent import candidates
        multiple=[len(candidates(d['text'],d['purpose']))>1 or '\n' in d['text'] for d in docs]
        if 'minimum' in cfg:
            a,b=cfg['minimum']
            multiple=[multi or len(d['purpose'].strip())<a or len(d['text'].strip())<b
                      for d,multi in zip(docs,multiple,strict=True)]
        output=list(initial)
        for typ,limit in [(True,cfg['multi_cut']),(False,cfg['cut'])]:
            ids=[i for i,flag in enumerate(multiple) if flag==typ and docs[i]['purpose']]
            if not ids:continue
            groups=apply(self.intent,dict(cut=limit),[docs[i] for i in ids],[initial[i] for i in ids])
            for i,values in zip(ids,groups,strict=True):output[i]=values
        return output

    def _predict_many(self,docs,params=None):
        params=params or self.cfg['settings']
        pieces=[list(chunks(doc['text'],self.span.international)) for doc in docs]
        if self.cfg.get('long_document_v2'):
            decisions={}
            threshold=self.cfg.get('long_document_chars')
            def extended_row(row,d):
                return len(row)>20 or (threshold is not None and len(d['text'])>threshold)
            for is_long in (False,True):
                policy=params if not is_long else {**params,**self.cfg['long_document']}
                keys=sorted({(s,d['purpose']) for row,d in zip(pieces,docs) if extended_row(row,d)==is_long for a,b,s in row})
                for i in range(0,len(keys),2048):
                    current=keys[i:i+2048]
                    fs=self.features(current,(policy,))
                    for pair,h in zip(current,fs,strict=True):
                        decisions[pair,is_long]=decide(h,bool(pair[1]),policy)
            return [[(a+x,a+y,k) for a,b,s in row for x,y,k in decisions[(s,d['purpose']),extended_row(row,d)]]
                    for row,d in zip(pieces,docs)]
        keys=sorted({(s,d['purpose']) for row,d in zip(pieces,docs) for a,b,s in row})
        extended={**params,**self.cfg.get('long_document',{})}
        decisions={}
        for i in range(0,len(keys),2048):
            current=keys[i:i+2048]
            fs=self.features(current,(params,extended))
            for pair,h in zip(current,fs):
                decisions[pair]=[decide(h,bool(pair[1]),policy) for policy in (params,extended)]
        return [[(a+x,a+y,k) for a,b,s in row for x,y,k in decisions[s,d['purpose']][len(row)>20]] for row,d in zip(pieces,docs)]

def decide(group,has_purpose,settings):
    out=[]
    for a,b,k,q,stats in group:
        verifier=max(range(6),key=stats.__getitem__)
        if 1<=k<=4:
            score=q+settings['agree']*(stats[k]-.5)
            if score>=settings['risk'] and stats[k]>=settings.get('min_verifier',0.):out.append((a,b,k))
        elif not k and 1<=verifier<=4 and stats[verifier]>=settings['backup']:
            out.append((a,b,verifier))
        elif has_purpose and (k==5 or not k and verifier==5):
            if k!=5 and stats[5]<settings['action']:continue
            if k==5 and q<settings['min_action']:continue
            if stats[7]>=settings['unrelated']:out.append((a,b,5))
    return out
