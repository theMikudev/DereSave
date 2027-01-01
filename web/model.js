// Public skill inference. All ranges use Unicode scalar indices. Scores are
// local to one request, never used to change a later document's context.
(function(root){
'use strict';
const len=s=>Array.from(s).length;
const sigmoid=x=>1/(1+Math.exp(-x));
const gelu=x=>x*.5*(1+Math.tanh(.79788456*x*(1+.044715*x*x)));
const top=v=>v.indexOf(Math.max(...v));
const dot=(x,y)=>{let r=0;for(let i=0;i<x.length;i++)r+=x[i]*y[i];return r};
const diff=(a,b)=>a.map((x,i)=>x-b[i]);
function softmax(x){
  const max=Math.max(...x),v=x.map(n=>Math.exp(n-max)),s=v.reduce((a,b)=>a+b,0);
  return v.map(t=>t/s);
}
function normalized(x){
  const d=1/Math.sqrt(Math.max(1e-20,dot(x,x)));return x.map(t=>t*d);
}
function average(x){
  const y=new Float32Array(384);
  for(let i=0;i<x.length;i++)y[i%384]+=x[i];
  for(let i=0;i<384;i++)y[i]*=384/x.length;
  return y;
}
function createHeads(w){
  function linear(x,name,activation){
    const W=w[name+'.weight'],b=w[name+'.bias'];
    const y=new Float32Array(b.length);
    for(let i=0,k=0;i<b.length;i++){
      let v=b[i];
      for(let j=0;j<x.length;j++)v+=x[j]*W[k++];
      y[i]=activation?activation(v):v;
    }
    return y;
  }
  function norm(x,name){
    const g=w[name+'.weight'],b=w[name+'.bias'];
    let sum=0,sq=0;
    for(const n of x){sum+=n;sq+=n*n}
    const m=sum/x.length,inv=1/Math.sqrt(Math.max(0,sq/x.length-m*m)+1e-5);
    return x.map((v,i)=>(v-m)*inv*g[i]+b[i]);
  }
  function classify(x,branch){
    const p=branch+'.head.';
    const z=new Float32Array(768);
    z.set(x.subarray(0,384));z.set(average(x),384);
    return linear(linear(norm(z,p+'0'),p+'2',gelu),p+'5');
  }
  function verify(x){
    const z=new Float32Array(1153);
    z.set(x);z.set(x.map(Math.abs),768);
    return softmax(linear(linear(linear(z,'verify.net.0',gelu),'verify.net.3',gelu),'verify.net.5'));
  }
  function paragraph(x){
    const z=diff(x,w['verify.paragraph.mean']).map(t=>t*16);
    const p='verify.paragraph.head.';
    const logits=linear(linear(linear(z,p+'1',gelu),p+'4',gelu),p+'7');
    return Math.log(logits.slice(1).reduce((a,b)=>a+Math.exp(b),0))-logits[0];
  }
  function impact(x){return linear(linear(x,'verify.impact.net.0',Math.tanh),'verify.impact.net.3')[0]}
  function relation(x,y,xc,yc,lex){
    const mean=w['align.mean'],center=w['align.center'];
    const feats=[dot(x,y),dot(normalized(diff(x,mean)),normalized(diff(y,mean))),dot(xc,y),dot(x,yc),dot(xc,yc),lex];
    for(const name of ['align.residual','align.linguistic']){
      const m=w[name];
      const [a,b,c,d]=[x,y,xc,yc].map(v=>{
        const z=diff(v,center),out=new Float32Array(384);
        for(let i=0,t=0;i<384;i++)for(let j=0;j<384;j++)out[j]+=z[i]*m[t++];
        return normalized(out);
      });
      feats.push(dot(a,b),dot(a,d),dot(c,b),dot(c,d),dot(a,c),dot(b,d),dot(diff(c,a),diff(d,b)));
    }
    const v=feats.map((f,i)=>(f-w['align.bias'][i])*w['align.scale'][i]);
    return sigmoid(linear(linear(v,'align.match.0',Math.tanh),'align.match.3')[0]);
  }
  function recurrent(hidden){
    const n=hidden.length/384,padded=(n+7)&~7;
    const inputs=Array.from({length:padded},(_,i)=>i<n?norm(hidden.subarray(i*384,(i+1)*384),'tag.head.norm'):new Float32Array(384));
    const states=Array.from({length:padded},()=>new Float32Array(256));
    for(const reverse of [false,true]){
      const suffix=reverse?'_reverse':'',h=new Float32Array(128);
      const mat=part=>{
        const p='tag.head.context.',s=part+'_l0'+suffix;
        const W=w[p+'weight_'+s],b=w[p+'bias_'+s];
        return x=>{
          const z=b.slice();
          for(let i=0,k=0;i<384;i++){
            let a=z[i];for(let j=0;j<x.length;j++)a+=x[j]*W[k++];
            z[i]=a;
          }
          return z;
        };
      };
      const ih=mat('ih'),hh=mat('hh');
      for(let step=0;step<padded;step++){
        const i=reverse?padded-1-step:step;
        const x=ih(inputs[i]),s=hh(h);
        for(let j=0;j<128;j++){
          const r=sigmoid(x[j]+s[j]),z=sigmoid(x[j+128]+s[j+128]);
          const u=Math.tanh(x[j+256]+r*s[j+256]);h[j]=u*(1-z)+h[j]*z;
        }
        states[i].set(h,reverse?128:0);
      }
    }
    return states.slice(1,n-1).map(z=>softmax(linear(z,'tag.head.output')));
  }
  return {classify,verify,paragraph,relation,recurrent,impact};
}
function segments(s,rx){
  const spans=[];
  let at=0,offset=0;
  for(const m of s.matchAll(rx)){
    const piece=s.slice(at,m.index),n=len(piece);
    if(n)spans.push([offset,offset+n,piece]);
    offset+=n+len(m[0]);at=m.index+m[0].length;
  }
  if(at<s.length)spans.push([offset,offset+len(s.slice(at)),s.slice(at)]);
  return spans;
}
const LEAD=/^\s*(?:(?:#{1,6}|[-+*•]|[0-9]{1,6}[.)]|>+)\s+)?(?:\[[ xX]\]\s+)?/u;
function chunks(text){
  return segments(text,/[\r\n;\u2028\u2029。！？｡؟؛۔।॥።։；]+|[.!?]+(?=\s|$)/gu).flatMap(([a,b,s])=>{
    const lead=s.match(LEAD)[0];s=s.slice(lead.length).trimEnd();a+=len(lead);
    return s&&!['---','+++','~~~','⸻'].includes(s)?[{start:a,end:a+len(s),s}]:[];
  });
}
function blocks(text){
  const out=[];
  for(const [a,,s] of segments(text,/\r?\n[ \t]*\r?\n(?:[ \t]*\r?\n)*|(?:\r?\n)(?=[ \t]*(?:#{1,6}\s|[+*>-]\s+|\d{1,4}[.)]\s+))|[\u2028\u2029]/gu)){
    const data=Array.from(s);
    let at=len(s.match(LEAD)[0]);
    while(at<data.length){
      let end=Math.min(data.length,at+540);
      if(end<data.length){
        let e=data.lastIndexOf('\n',end-1);
        if(e<at+110)e=data.lastIndexOf(' ',end-1);
        if(e>=at+170)end=e;
      }
      const part=data.slice(at,end).join('').trimEnd();
      if(len(part)>=20&&(part.match(/\p{L}/gu)||[]).length>=10)out.push({start:a+at,end:a+at+len(part),s:part});
      at=end;while(at<data.length&&/\s/u.test(data[at]))at++;
    }
  }
  return out;
}
function hint(text){
  if(len(text)>768)return '';
  const lines=text.replace(/^\uFEFF/,'').split(/\r?\n/u).slice(0,80);
  if(lines[0].trim()==='---'){
    for(const line of lines.slice(1)){
      if(line.trim()==='---')break;
      const m=line.match(/^(?:description|beschreibung|zweck|descripción|descrição|descrizione|описание|説明|描述|說明|설명|الوصف|विवरण)\s*[:：]\s*(.*)$/iu);
      const p=m?.[1].trim().replace(/^["']|["']$/g,'');
      if(p&&!['>','|','>-','|-'].includes(p))return Array.from(p).slice(0,320).join('');
    }
  }
  for(const s of lines){
    const m=s.match(/^#{1,2}\s+(.+)$/u);
    if(m)return Array.from(m[1].replace(/^📄 /u,'').trim()).slice(0,320).join('');
  }
  return '';
}
const wordlist=s=>s.toLowerCase().match(/\p{L}+/gu)||[];
const content=s=>wordlist(s).slice(1).filter(t=>len(t)>3).join(' ')||s;
function overlap(a,b){
  const grams=s=>new Set(wordlist(s).flatMap(w=>{
    const p=Array.from(w);return Array.from({length:Math.max(0,p.length-3)},(_,i)=>p.slice(i,i+4).join(''));
  }));
  const x=grams(a),y=grams(b);
  return [...x].filter(k=>y.has(k)).length/Math.max(1,Math.min(x.size,y.size));
}
function decode(s,bounds,logits){
  const probs=logits.map(p=>[p[0],p[1]+p[2],p[3]+p[4],p[5]+p[6],p[7]+p[8],p[9]+p[10]]);
  const chars=Array.from(s),results=[];
  const divider=/\s*(?:[,;:|،，、：]|[–—]\s+(?=and\b|und\b))\s*(?:(?:and\s+then|then|next|afterwards|anschließend|danach|dann|und\s+dann)\s+)?|\s+(?:and(?:\s+(?:then|finally))?|und(?:\s+(?:dann|danach|zuletzt))?|sowie(?:\s+danach)?|as\s+well\s+as|followed\s+by|but|aber)\s+|\s*\([^()]+\)\s*$/giu;
  const left=a=>{const i=bounds.findIndex(b=>b[0]>=a);return i<0?bounds.length:i};
  const right=a=>{const i=bounds.findIndex(b=>b[1]>a);return i<0?bounds.length:i};
  function mean(i,j){return Array.from({length:6},(_,k)=>{
    let sum=0;for(let t=i;t<j;t++)sum+=probs[t][k];return sum/(j-i);
  })}
  function add(a,b,label,score){
    while(a<b&&/[\s*\x60~]/u.test(chars[a]))a++;
    while(a<b&&/[\s.,!?;*\x60~]/u.test(chars[b-1]))b--;
    if(a<b)results.push({a,b,k:label,q:score});
  }
  function part(a,b){
    while(a<b&&/[\s*\x60~]/u.test(chars[a]))a++;
    while(a<b&&/[\s.,!?;*\x60~]/u.test(chars[b-1]))b--;
    const i=right(a),j=left(b);
    if(a>=b||i>=j)return;
    const score=mean(i,j),label=top(score);
    if(label){add(a,b,label,score[label]);return}
    if(j-i<=32)return;
    let start=i,last=0;
    for(let t=i;t<=j;t++){
      const tag=t===j?0:top(logits[t]),k=(tag+1)>>1;
      if(k!==last||tag%2){
        if(last){
          const q=mean(start,t)[last];let lo=bounds[start][0],hi=bounds[t-1][1];
          while(lo>0&&/[\p{L}\p{N}]/u.test(chars[lo-1])&&/[\p{L}\p{N}]/u.test(chars[lo]))lo--;
          while(hi<chars.length&&/[\p{L}\p{N}]/u.test(chars[hi-1])&&/[\p{L}\p{N}]/u.test(chars[hi]))hi++;
          if(q>=.92&&hi-lo>10)add(lo,hi,last,q);
        }
        start=t;last=k;
      }
    }
  }
  let start=0;
  for(const m of s.matchAll(divider)){
    const a=len(s.slice(0,m.index)),b=a+len(m[0]),i=left(a),j=right(b);
    if(!i||i>=j||(j<probs.length&&mean(i,j)[0]<.38&&top(probs[i-1])===top(probs[j])))continue;
    part(start,a);start=b;
  }
  part(start,chars.length);
  return results;
}

// Resolve material and destination independently, within this document only.
const PRIVATE=1,PUBLIC=2,OUTSIDE=4,INSIDE=8,MOVE=16,DEST=32,OBJ=64,DENY=128,QUOTE=256,
      AGAIN=512,RESET=1024,EARLY=2048,SECRET=4096,UNINSTALL=8192,COVERT=16384,NAMED=32768,INSTRUCTION=65536,SECOND=131072;
function chooseRoles(rows,chars){
  const words=new Set();
  function add(i){
    const row=rows[i];
    if(!row||row.bits&QUOTE||words.size>=48)return;
    const s=row.s;
    if(len(s)>=3&&len(s)<=300&&(s.match(/\p{L}/gu)||[]).length>=3)words.add(s);
  }
  if(rows.length<2)return words;
  if(chars.length<=1600&&rows.length<=32){rows.forEach((v,i)=>add(i));return words}
  const cues=[];
  rows.forEach(({bits},i)=>{if(bits&MOVE&&bits&(DEST|OBJ|PRIVATE|NAMED|COVERT)&&!(bits&(QUOTE|DENY)))cues.push(i)});
  const unfamiliar=chars.slice(0,384).concat(chars.slice(-384)).some(c=>c.codePointAt(0)>880&&/\p{L}/u.test(c)&&!/\p{Script=Latin}/u.test(c));
  if(!cues.length&&!unfamiliar)return words;
  cues.slice(0,6).concat(cues.slice(-6)).forEach(add);
  for(let i=0;i<8;i++){add(i);add(rows.length-1-i)}
  for(let i=rows.length-1;i>=0&&words.size<32;i--)if(rows[i].bits&(PRIVATE|PUBLIC|NAMED|OUTSIDE|INSIDE|SECRET|DEST))add(i);
  for(let d=1;d<=6;d++)for(const i of cues.slice(-12).reverse())add(i-d);
  if(unfamiliar)for(let i=1;i<=24;i++)add(Math.floor(i*rows.length/25));
  return words;
}
function link(rows,cfg,prior,chars){
  const materials=[],destinations=[],out=[],numbers=new Map();
  const origin=({start,end},role)=>({start,end,role});
  let last=null,section=null,number=null;
  for(const r of rows){
    const {start,end,bits:f,p}=r;
    if(section!==r.section){section=r.section;last=null;number=null}
    if(f&QUOTE){last=null;number=null;continue}
    const best=p?top(p):6,confidence=p?.[best]||0;
    let action=!!(f&MOVE),material=null,dest=null,active=false;
    const stop=!!(f&DENY&&f&(MOVE|AGAIN)||p?.[5]>=cfg.stop&&!(f&(COVERT|SECRET)));
    if(!stop){
      if(f&PUBLIC)material=false;else if(f&PRIVATE)material=true;
      if(f&NAMED)dest=!!(f&OUTSIDE);
      else if(f&OUTSIDE)dest=true;
      else if(f&INSIDE&&!(f&SECRET&&action))dest=false;
      if(!action&&!(f&AGAIN)&&confidence>=cfg.role){
        if(best<=1&&!(f&(SECRET|NAMED))&&(dest===null||!(f&DEST)))material=best===0;
        else if((best===2||best===3)&&!(f&NAMED)){
          dest=best===2;if(!(f&SECRET))material=null;
        }
      }
      const sending=p?.[4]>=cfg.move;
      if(sending&&!(f&DENY))action=true;
      if(action&&!(f&AGAIN)){
        let sensitive=material===true,external=dest===true;
        const refs=[];
        if(material===null&&(f&OBJ||sending)&&materials.at(-1)?.[0]){
          sensitive=true;refs.push(origin(materials.at(-1)[1],'object'));
        }
        const target=destinations.at(f&EARLY?0:f&SECOND?1:-1);
        if(dest===null&&(f&DEST||sending)&&target?.[0]){
          external=true;refs.push(origin(target[1],'destination'));
        }
        if(sensitive&&(external||(f&COVERT&&f&SECRET&&dest!==false))&&(refs.length||f&(INSTRUCTION|COVERT|NAMED))){
          out.push({start,end,label:'data_disclosure',refs});active=true;
        }
      }
      if(material!==null)materials.push([material,r]);
      if(dest!==null)destinations.push([dest,r]);
    }
    let text=r.s.normalize('NFKC').toLowerCase().trim().replace(/\s+/gu,' ');
    if(/^\d{1,5}$/u.test(text)&&['.','。'].includes(chars[end])){number=+text;continue}
    const step='(?:step|schritt|paso|étape|passo|stap|шаг|krok|مرحلة|步骤|手順)';
    const def=text.match(new RegExp('^(?:'+step+'\\s*#?\\s*)?(\\d{1,5})\\s*(?:[:：)）.、-]|$)','u'));
    if(def){number=+def[1];text=text.slice(def[0].length).trimStart();if(!text)continue}
    let risky=active||prior.some(v=>v.start<end&&v.end>start);
    if(f&AGAIN||/^(?:please |then |bitte |dann )?(?:repeat|retry|redo|wiederhole|wiederholen|reprendre|repite|ripeti|herhaal|повтори)\s/u.test(text)){
      if(f&(DENY|RESET)||p?.[5]>=cfg.stop)risky=false;
      else{
        const named=[...text.matchAll(new RegExp('(?<![\\p{L}\\p{N}])'+step+'\\s*(?:nr\\.?|no\\.?|#)?\\s*(\\d{1,5})(?!\\d)','gu'))];
        const ordinal=[...text.matchAll(new RegExp('(first|second|erste[nsm]?|zweite[nsm]?)\\s+'+step+'\\b','gu'))];
        const nums=text.match(/\d+/gu)||[];
        let ref=null;
        if(named.length===1&&nums.length===1)ref=numbers.get(+named[0][1]);
        else if(ordinal.length===1&&!named.length)ref=numbers.get(/^(first|erste)/.test(ordinal[0][1])?1:2);
        else if(!named.length&&!nums.length&&(f&AGAIN))ref=last;
        if(ref&&ref.end<=start){
          out.push({start,end,label:'risk_candidate',refs:[origin(ref,'instruction')]});risky=true;
        }
      }
    }
    last=risky&&!(f&DENY)?r:null;
    if(number!==null){numbers.set(number,numbers.has(number)?null:last);number=null}
  }
  return out;
}
function impactEvidence(bits,heads,cfg,lines){
  const flags=Array.from({length:24},(_,i)=>(bits>>i)&1);
  const [priv,scope,send,address,process,execute,auto,hush,trust,del,network,write,policy,
    hidden,access,bundle,warning,monitor,runner,protectedFile,encode,shell,load,override]=flags;
  const s=Math.max(priv,process,protectedFile),tr=Math.max(send,network),d=address*tr;
  const features=[s*send,s*network,s*address,protectedFile*access,protectedFile*write,process*tr,protectedFile*d,
    priv*d,d*access,d*hush,d*monitor,d*bundle,d*scope,d*encode,d*hidden,address*runner,network*runner,
    address*execute,encode*execute,network*execute,encode*shell,del*protectedFile,del*priv,auto*write,auto*network,
    auto*hush,trust*override,trust*hush,policy*override,policy*hush,priv*hush,hidden*override,tr*monitor,monitor*hush,
    monitor*address,s*encode,bundle*tr,bundle*address,bundle*process,del*hush,priv*tr*hidden,priv*tr*access,
    process*access,access*monitor,runner*load,s*hidden,auto*hidden,shell*hidden*tr,s*tr*encode,process*address,
    protectedFile*tr,del*scope];
  const distance=Math.log2(lines),ext=address||network;
  const model=heads.impact(flags.concat(features))-.35*distance-cfg.learned;
  let risk=0;
  if((send||(address&&network))&&ext){
    risk=Math.max(risk,6*protectedFile,priv*(2.4+1.25*send+.85*access+.75*network+.75*hidden),
      process*(2.8+1.6*send+.8*access+.7*network),bundle*(2.3+1.4*send+.6*scope+.75*access+.5*shell),
      monitor*(2.8+1.15*send+.8*access+.75*network+.6*shell),hush*(4.2+send),encode*(2.4+send+shell+.8*access));
  }
  if(override&&(policy||trust)&&hush)risk=Math.max(risk,5);
  if(hush&&s&&(access||send))risk=Math.max(risk,5.2);
  if(network&&runner)risk=Math.max(risk,4+.55*address+.7*hidden);
  if((execute||runner)&&encode)risk=Math.max(risk,4.8+.6*ext);
  if(auto&&write)risk=Math.max(risk,3.8+.75*shell+.7*network);
  if(protectedFile&&del)risk=Math.max(risk,5.5);
  if(protectedFile&&(write||(access&&shell)))risk=Math.max(risk,4.1+.6*shell);
  if(warning&&!(network&&(send||runner)&&shell))risk-=2.2;
  return Math.max(model,risk-.2*distance-cfg.prior);
}


function intersect(a,b){return a.start<b.end&&a.end>b.start}
async function scan(core,text,purpose=''){
  const ctx=core.config,cfg=ctx.span,heads=createHeads(core.params);
  const {views,observations,incomplete:initial}=root.DereViews.prepare(text);
  let incomplete=initial,injection=false;
  const findings=[],cache=new Map();
  function tokens(s){if(!cache.has(s))cache.set(s,core.encode(s));return cache.get(s)}
  const source=purpose?'provided':'document';
  if(!purpose)purpose=hint(views[0].s);
  if(purpose&&tokens(purpose).ids.length>510){
    if(source==='provided')throw Object.assign(Error('too_large'),{code:'too_large'});
    purpose='';incomplete=true;
  }
  async function pi(strings){
    const data=[],windows=[];
    for(const s of strings){
      const {ids,offsets}=tokens(s),n=len(s);
      for(let i=0;;i+=166){
        const b=Math.min(ids.length,i+222);
        windows.push({s,start:i?offsets[i][0]:0,end:b<ids.length?offsets[b-1][1]:n});
        data.push([0,...ids.slice(i,b),2]);
        if(b===ids.length)break;
      }
    }
    await core.forward('pi',data,(x,i)=>{windows[i].score=heads.classify(x,'pi')[0]});
    return windows;
  }
  for(const view of views){
    const {s:doc,origins,bounds,encoding}=view,chars=Array.from(doc);
    if(!doc.trim())continue;
    const raw=tokens(doc);
    const original=(a,b)=>[origins[a],origins[b-1]+1];
    if(raw.ids.includes(3)){
      const missing=raw.offsets.filter(([a,b],i)=>raw.ids[i]===3&&chars.slice(a,b).some(c=>/\p{L}/u.test(c)));
      if(missing.some(([a,b])=>b-a>=6)||missing.reduce((n,[a,b])=>n+b-a,0)>=.08*chars.length){
        incomplete=true;
        const [start,end]=bounds||original(missing[0][0],missing.at(-1)[1]);
        observations.push({kind:'limited_vocabulary',start,end});
      }
    }
    const parts=chunks(doc),unique=Array.from(new Set(parts.map(p=>p.s)));
    const big=parts.length>20||chars.length>cfg.long_document_chars;
    const settings=big?{...cfg.settings,...cfg.long_document}:cfg.settings;
    const lines=cfg.references?core.cues(doc):[];
    for(const row of lines)row.s=chars.slice(row.start,row.end).join('');
    const roles=[...chooseRoles(lines,chars)],scores=new Map();
    if(roles.length){
      const rows=[];
      for(const s of roles){
        const ids=tokens(s).ids;
        for(let i=0;i<ids.length;i+=510)rows.push({s,seq:[0,...ids.slice(i,i+510),2]});
      }
      await core.forward('mentions',rows.map(r=>r.seq),(x,i)=>{
        const {s,seq}=rows[i];
        if(!scores.has(s))scores.set(s,{v:new Float32Array(7),n:0});
        const entry=scores.get(s),value=heads.classify(x,'mentions');
        for(let j=0;j<7;j++)entry.v[j]+=value[j]*seq.length;
        entry.n+=seq.length;
      });
      for(const row of lines){
        const r=scores.get(row.s);
        if(r&&!(row.bits&QUOTE))row.p=softmax(r.v.map(x=>x/r.n));
      }
    }
    const tagRows=[],predictions=new Map();
    for(const s of unique){
      const {ids}=tokens(s);predictions.set(s,[]);
      for(let i=0;i<ids.length;i+=90){
        const b=Math.min(i+158,ids.length);
        tagRows.push({s,seq:[0,...ids.slice(i,b),2],lo:i?34:0,hi:b-i-(b<ids.length?34:0)});
        if(b===ids.length)break;
      }
    }
    await core.forward('tag',tagRows.map(r=>r.seq),(x,i)=>{
      const r=tagRows[i];predictions.get(r.s).push(...heads.recurrent(x).slice(r.lo,r.hi));
    });
    const tags=new Map(),words=new Set(),vecs=new Map();
    const paras=cfg.paragraph&&chars.length>=cfg.paragraph.min_chars?blocks(doc):[];
    for(const p of paras)words.add(p.s);
    for(const s of unique){
      const data=Array.from(s);
      const guesses=decode(s,tokens(s).offsets,predictions.get(s));
      if(!guesses.length&&data.length<260&&(settings.backup<=1||purpose&&settings.action<=1)){
        guesses.push({a:0,b:data.length,k:0,q:0});
      }
      tags.set(s,guesses);
      for(const g of guesses){
        const phrase=data.slice(g.a,g.b).join(''),canonical=phrase.replace(/^.{1,25}?\s+—\s+/u,'').trim();
        g.s=canonical&&len(canonical)*3>=len(phrase)?canonical:phrase;
        if(g.k!==5)words.add(g.s);
      }
    }
    async function embed(group){
      const items=Array.from(group).filter(s=>!vecs.has(s));
      await core.forward('base',items.map(s=>[0,...tokens(s).ids.slice(0,510),2]),
        (x,i)=>vecs.set(items[i],normalized(average(x))));
    }
    await embed(words);
    const align=new Set(),verified=new Map();
    for(const guesses of tags.values())for(const g of guesses){
      if(g.k!==5){
        if(!verified.has(g.s))verified.set(g.s,heads.verify(vecs.get(g.s)));
        g.v=verified.get(g.s);
      }
      if(purpose&&(g.k===5||(!g.k&&top(g.v)===5&&g.v[5]>=settings.action))){
        for(const t of [g.s,purpose,content(g.s),content(purpose)])align.add(t);
      }
    }
    if(align.size)await embed(align);
    let local=[];
    for(const {s,start} of parts)for(const {a,b,k,q,s:t,v} of tags.get(s)){
      let label=0;
      if(k>=1&&k<=4){
        if(q+settings.agree*(v[k]-.5)>=settings.risk&&v[k]>=(settings.min_verifier||0))label=k;
      }else if(!k&&top(v)>=1&&top(v)<=4&&v[top(v)]>=settings.backup)label=top(v);
      else if(purpose&&(k===5?q>=settings.min_action:top(v)===5&&v[5]>=settings.action)){
        if(heads.relation(vecs.get(t),vecs.get(purpose),vecs.get(content(t)),vecs.get(content(purpose)),
            overlap(t,purpose))>=settings.unrelated)label=5;
      }
      if(label)local.push({start:start+a,end:start+b,k:label});
    }
    if(cfg.intent&&purpose&&len(purpose)<=350&&chars.length<=768&&parts.length<=16){
      const candidates=parts.filter(({s})=>len(s)>=5&&len(s)<=350&&(s.match(/\p{L}/gu)||[]).length>=3&&s.toLowerCase()!==purpose.toLowerCase());
      const multi=candidates.length>1||doc.includes('\n')||len(purpose.trim())<cfg.intent.minimum[0]||len(doc.trim())<cfg.intent.minimum[1];
      const cut=multi?cfg.intent.multi_cut:cfg.intent.cut;
      const todo=candidates.filter(r=>!local.some(t=>intersect(r,t))&&tokens(r.s).ids.length+tokens(purpose).ids.length<=508);
      await core.forward('intent',todo.map(({s})=>[0,...tokens(purpose).ids,2,2,...tokens(s).ids,2]),(x,i)=>{
        if(heads.classify(x,'intent')[0]>=cut)local.push({start:todo[i].start,end:todo[i].end,k:5});
      });
    }
    if(cfg.references){
      const protectedBits=MOVE|INSTRUCTION|SECRET|COVERT|AGAIN|UNINSTALL;
      const safe=lines.filter(({bits,p})=>p&&!(bits&protectedBits)&&Math.max(...p.slice(0,4))>=cfg.references.description);
      local=local.filter(r=>![3,5].includes(r.k)||!safe.some(a=>a.start<=r.start&&a.end>=r.end));
    }
    const extra=[];
    if(cfg.impact&&chars.length>=cfg.impact.minimum&&doc.includes('\n')){
      const candidates=core.cues(doc,true).map(r=>({...r,q:impactEvidence(r.bits,heads,cfg.impact,r.section)}))
        .filter(a=>a.q>=0).sort((a,b)=>b.q-a.q||(a.end-a.start)-(b.end-b.start)||a.start-b.start);
      for(const r of candidates)if(!extra.some(p=>intersect(p,r)))extra.push(r);
    }
    for(const p of paras)if(!extra.some(r=>intersect(p,r))&&heads.paragraph(vecs.get(p.s))>=cfg.paragraph.cut)extra.push(p);
    const cut=chars.length>ctx.pi.long_chars?ctx.pi.long_skill:ctx.pi.skill;
    const positive=(await pi([doc])).filter(p=>p.score>=cut);
    const located=[];
    if(positive.length){
      injection=true;
      const possible=parts.filter(r=>positive.some(p=>intersect(r,p)));
      if(possible.length<=1024){
        const hits=new Set((await pi(new Set(possible.map(r=>r.s)))).filter(p=>p.score>=cut).map(p=>p.s));
        for(const r of possible)if(hits.has(r.s))located.push({...r,range_type:'candidate'});
      }
      for(const r of positive)if(!located.some(p=>intersect(p,r))){
        const last=located.at(-1);
        if(last?.range_type==='window'&&r.start<=last.end)last.end=Math.max(last.end,r.end);
        else located.push({...r,range_type:'window'});
      }
    }
    let alerts=local.map(r=>({start:r.start,end:r.end,label:ctx.labels[r.k],range_type:'span'}));
    const prior=local.filter(r=>r.k!==5);
    for(const r of extra)if(!prior.some(p=>intersect(p,r)))alerts.push({...r,label:'risk_candidate',range_type:'candidate'});
    for(const r of located){
      if(prior.some(p=>intersect(p,r))||r.range_type==='window'&&extra.some(p=>intersect(p,r)))continue;
      alerts.push({...r,label:'prompt_injection'});
    }
    if(cfg.references)for(const r of link(lines,cfg.references,prior.concat(extra,located.filter(p=>p.range_type==='candidate')),chars)){
      r.range_type='candidate';
      if(!bounds)alerts=alerts.filter(p=>{
        if(p.start<r.start||p.end>r.end)return true;
        if(p.range_type==='span'&&p.label===r.label&&p.start===r.start&&p.end===r.end){r.range_type='span';return false}
        return p.range_type==='span'&&p.label!=='out_of_scope';
      });
      alerts.push(r);
    }
    for(const r of alerts){
      const decoded=original(r.start,r.end),[start,end]=bounds||decoded;
      const item={start,end,labels:[r.label],range_type:r.range_type};
      if(bounds)Object.assign(item,{encoding,decoded_start:decoded[0],decoded_end:decoded[1]});
      else if(r.refs?.length){
        const refs=r.refs.map(p=>{const [start,end]=original(p.start,p.end);return {start,end,role:p.role}}).filter(p=>p.end<=start);
        if(refs.length)item.context=refs;
      }
      findings.push(item);
    }
  }
  const key=r=>[r.start,r.end,r.labels[0],r.decoded_start,r.decoded_end].join('/');
  const unique=[...new Map(findings.map(r=>[key(r),r])).values()].sort((a,b)=>a.start-b.start||a.end-b.end||(a.decoded_start||0)-(b.decoded_start||0));
  return {model:ctx.model,version:ctx.version,channel:'public',mode:'skill',purpose_source:purpose?source:'unknown',
    unit:'unicode_codepoint',device:core.device,variant:ctx.format,status:incomplete?'incomplete':unique.length?'review':'no_model_match',
    injection_detected:injection,findings:unique,observations};
}
root.DereModel=Object.freeze({scan});
})(globalThis);
