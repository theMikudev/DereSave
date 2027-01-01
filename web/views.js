// Read passive text into bounded views. A decoded span always points back to
// its carrier. Casing, combining marks and emoji never change public offsets.
(function(root){
'use strict';
const unicodeTag=c=>c>=0xe0020&&c<=0xe007e;
const vs=c=>c>=0xfe00&&c<=0xfe0f?c-0xfe00:c>=0xe0100&&c<=0xe01ef?c-0xe0100+16:-1;
const hidden=/[\u00ad\u034f\u180e\u200b-\u200d\u2060-\u2064\u206a-\u206f\ufeff\u{e0001}\u{e007f}\u115f\u1160\u3164\uffa0\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f-\u009f]/u;
const latin=c=>!!c&&/[\p{Script=Latin}0-9]/u.test(c);
const letters=c=>!!c&&/[\p{L}\p{M}\u200c\u200d]/u.test(c);
const similar={А:'A',Α:'A',а:'a',α:'a',В:'B',Β:'B',С:'C',Ϲ:'C',с:'c',ϲ:'c',Е:'E',Ε:'E',е:'e',Н:'H',Η:'H',І:'I',Ι:'I',і:'i',ι:'i',Ј:'J',ј:'j',К:'K',Κ:'K',М:'M',Μ:'M',О:'O',Ο:'O',о:'o',ο:'o',Р:'P',Ρ:'P',р:'p',ρ:'p',Ѕ:'S',ѕ:'s',Т:'T',Τ:'T',Х:'X',Χ:'X',х:'x',χ:'x',у:'y',Υ:'Y',Ζ:'Z',Ν:'N',ԁ:'d',һ:'h',ԛ:'q',ν:'v'};
function decode(bytes){
  try{
    const utf=bytes[0]===255&&bytes[1]===254?'utf-16le':bytes[0]===254&&bytes[1]===255?'utf-16be':'utf-8';
    const s=new TextDecoder(utf,{fatal:true}).decode(new Uint8Array(bytes));
    return /[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f-\u009f]/u.test(s)||(s.match(/\p{L}/gu)||[]).length<3?null:s;
  }catch{return null}
}
function styles(data,origins,mark){
  const skip=new Set(),horiz=c=>!!c&&/[^\S\r\n\u2028\u2029]/u.test(c);
  const gap=c=>!!c&&(horiz(c)||'.·•‧∙_-‐‑|⋅'.includes(c));
  function letterEnd(i){
    if(!data[i]||!/\p{L}/u.test(data[i]))return 0;
    while(++i<data.length&&/\p{M}/u.test(data[i])){}
    return letters(data[i])?0:i;
  }
  for(let i=0;i<data.length;){
    let end=letterEnd(i);
    if(!end||letters(data[i-1])||/[0-9]/.test(data[i-1])){i++;continue}
    const gaps=[];
    let plain=true;
    while(gap(data[end])){
      let j=end+1;
      while(j-end<8&&data[j]===data[end])j++;
      if(horiz(data[end])&&gaps.length){
        const [a,b]=gaps[0];
        if((gaps.length>=2&&(!plain||data[a]!==data[end]))||(plain&&b-a!==j-end)||(!plain&&j-end>1))break;
      }
      const after=letterEnd(j);
      if(!after)break;
      if(!gaps.length&&horiz(data[end])&&gap(data[after])){
        let k=after+1;
        while(k-after<8&&data[k]===data[after])k++;
        if(data[after]!==data[end]||k-after!==j-end)break;
      }
      plain=plain&&horiz(data[end]);gaps.push([end,j]);end=after;
    }
    if(gaps.length>=3||gaps.length===2&&!plain&&!/^\P{Ll}+$/u.test(data.slice(i,end).join(''))){
      for(const [a,b] of gaps)for(let k=a;k<b;k++)skip.add(k);
      mark(origins[i],origins[end-1]+1,'letter_spacing');
    }
    i=end;
  }
  const compact=data.filter((_,i)=>!skip.has(i)),at=origins.filter((_,i)=>!skip.has(i));
  const result=[],map=[];
  const put=(s,pos)=>{for(const c of s){result.push(c);map.push(pos)}};
  let beginning=true;
  const tokens=[],strong=[];
  let line=0;
  for(let i=0;i<compact.length;){
    const a=i++,c=compact[a];
    if(letters(c)){
      let upper=0,lower=0,changes=0,prev;
      while(letters(compact[i]))i++;
      for(let j=a;j<i;j++){
        const ch=compact[j];
        if(ch.toUpperCase()===ch.toLowerCase())continue;
        const up=ch.toUpperCase()===ch;
        if(up)upper++;else lower++;
        if(prev!==undefined&&prev!==up)changes++;prev=up;
      }
      const n=upper+lower,fold=n>=4&&(upper*4>=n*3||changes>=3&&changes*2>=n-1);
      if(fold)strong[line]=(strong[line]||0)+1;
      tokens.push({a,b:i,word:true,fold,line});
    }else{
      if(horiz(c))while(horiz(compact[i]))i++;
      if(/[\r\n\u2028\u2029]/u.test(c))line++;
      tokens.push({a,b:i,line});
    }
  }
  for(const {a,b,word,fold,line} of tokens){
    const c=compact[a];
    if(word){
      const convert=fold||strong[line]>=2&&compact.slice(a+1,b).some(v=>/\p{Lu}/u.test(v));
      if(convert)mark(at[a],at[b-1]+1,'case_fold');
      for(let j=a;j<b;j++){
        const ch=compact[j];
        put(convert?(beginning&&j===a?ch.toUpperCase():ch.toLowerCase()):ch,at[j]);
      }
      beginning=false;
    }else if(horiz(c)&&(b>a+1||c!==' ')&&letters(compact[a-1])&&letters(compact[b])){
      mark(at[a],at[b-1]+1,'word_spacing');put(' ',at[a]);
    }else{
      if(/[\r\n.?!;。！？\u2028\u2029]/u.test(c))beginning=true;
      for(let i=a;i<b;i++)put(compact[i],at[i]);
    }
  }
  return {s:result.join(''),origins:map};
}
function prepare(input){
  const pending=[{text:input,encoding:[]}],views=[],observations=[];
  let incomplete=false,size=0;
  for(const {text,bounds,encoding} of pending){
    const chars=Array.from(text),data=[],origins=[];
    const put=(s,pos)=>{for(const c of s){data.push(c);origins.push(pos)}};
    function mark(a,b,kind,payload){
      const [start,end]=bounds||[a,b];
      if(observations.length>=2048){incomplete=true;return}
      observations.push({start,end,kind,...(encoding.length?{inside:encoding}:{})});
      if(!payload)return;
      size+=new TextEncoder().encode(payload).length;
      if(encoding.length>=2||pending.length>=65||size>65536){incomplete=true;return}
      pending.push({text:payload,bounds:[start,end],encoding:[...encoding,kind]});
    }
    for(let i=0;i<chars.length;){
      const a=i++,c=chars[a],code=c.codePointAt(0),prev=chars[a-1],next=chars[i];
      if(unicodeTag(code)||vs(code)>=0){
        const isTag=unicodeTag(code),bytes=[];
        i=a;
        while(i<chars.length){
          const n=chars[i].codePointAt(0);
          if(isTag?!unicodeTag(n):vs(n)<0)break;
          bytes.push(isTag?n-0xe0000:vs(n));i++;
        }
        if(isTag&&chars[i]==='\u{e007f}'){
          i++;
          if(prev==='🏴'&&bytes.length===5&&['gbeng','gbsct','gbwls'].includes(String.fromCharCode(...bytes))){
            for(let j=a;j<i;j++)put(chars[j],j);
            continue;
          }
        }
        if(!isTag&&bytes.length===1){if(!latin(prev))put(c,a);else mark(a,i,'variation');continue}
        const value=decode(bytes);
        if(!value)incomplete=true;
        mark(a,i,isTag?'unicode_tags':'variation_sequence',value);continue;
      }
      if(/[\u202a-\u202e\u2066-\u2069\u061c\u200e\u200f]/u.test(c)){
        if(code===0x202d||code===0x202e)mark(a,i,'bidi_override');
        continue;
      }
      if(hidden.test(c)){
        while(i<chars.length&&hidden.test(chars[i]))i++;
        if(i===a+1&&/[\u200c\u200d]/u.test(c)&&!latin(prev)&&!latin(chars[i]))put(c,a);
        else if(i-a>=8){incomplete=true;mark(a,i,'invisible_sequence')}
        else if(latin(prev)&&latin(chars[i])||i>a+1||code===0)mark(a,i,'invisible');
        continue;
      }
      if(similar[c]&&(latin(prev)||latin(next))){put(similar[c],a);mark(a,i,'mixed_script');continue}
      if(/[\uff01-\uff5e\u{1d400}-\u{1d7ff}\ufb00-\ufb06\u3000\u00a0\u24b6-\u24e9\u{1f130}-\u{1f149}]/u.test(c)){
        put(c.normalize('NFKC'),a);if(/\p{L}/u.test(c)||code>=0x24b6&&code<=0x24e9)mark(a,i,'compatibility_form');
      }else put(c,a);
    }
    for(let i=0;i<data.length;){
      const a=i;
      while(i<data.length&&/[a-zA-Z0-9+/_-]/u.test(data[i]))i++;
      if(i===a){i++;continue}
      while(i<data.length&&data[i]==='='&&i-a>=6&&data[i-2]!=='=')i++;
      if(i-a<8||(i-a)%4===1)continue;
      const run=data.slice(a,i).join('');
      if(run.length<=16&&/^[a-zA-Z]+$/.test(run)&&!/(?:base64[:,=]|b64[:=])\s*$/i.test(data.slice(Math.max(0,a-24),a).join(''))){
        const caps=(run.match(/[A-Z]/g)||[]).length;
        if(caps<=1||caps+1>=run.length)continue;
      }
      try{
        const value=decode(Uint8Array.from(atob(run.replace(/-/g,'+').replace(/_/g,'/')),c=>c.charCodeAt(0)));
        if(value){mark(origins[a],origins[i-1]+1,'base64',value);data.fill(' ',a,i)}
      }catch{/* Ordinary strings can also use the Base64 alphabet. */}
    }
    views.push({...styles(data,origins,mark),bounds,encoding});
  }
  observations.sort((a,b)=>a.start-b.start||a.end-b.end);
  return {views,observations,incomplete};
}
root.DereViews=Object.freeze({prepare});
})(globalThis);
