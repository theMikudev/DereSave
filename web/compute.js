// Standalone runtime for the pinned MiniLM graph. No scripts or operator
// implementations from the model file are evaluated. Read tensor data only.
(function(root) {
'use strict';
const utf8=new TextDecoder('utf-8',{fatal:true});
const fail=()=>{throw Object.assign(Error('integrity'),{code:'integrity'})};
function parameters(bytes) {
  const size=Number(new DataView(bytes.buffer,bytes.byteOffset).getBigUint64(0,true));
  if(size>1e6||size+8>bytes.length)fail();
  const header=JSON.parse(utf8.decode(bytes.subarray(8,8+size)));
  const out=Object.create(null);
  for(const [name,v] of Object.entries(header)){
    const [a,b]=v.data_offsets,n=v.shape.reduce((x,y)=>x*y,1),offset=bytes.byteOffset+8+size+a;
    const Type=v.dtype==='F32'?Float32Array:v.dtype==='I8'?Int8Array:null;
    if(!Type||a<0||b-a!==n*Type.BYTES_PER_ELEMENT||size+8+b>bytes.length)fail();
    out[name]=new Type(bytes.buffer,offset,n);
  }
  return out;
}
// Only the ONNX initializer fields used in the hash-pinned upstream file.
function* fields(data){
  let i=0;
  function integer(){
    let v=0;
    for(let s=1;s<=2**49;s*=128){
      if(i>=data.length)fail();
      const b=data[i++]; v+=s*(b&127);
      if(!(b&128))return v;
    }
    fail();
  }
  while(i<data.length){
    const tag=integer(),wire=tag&7,id=tag>>>3;
    if(wire===0){yield [id,integer()];continue}
    const n=wire===2?integer():wire===5?4:wire===1?8:fail();
    if(i+n>data.length)fail();
    yield [id,data.subarray(i,i+n)];
    i+=n;
  }
}
function foundation(bytes) {
  let graph;
  for (const [field,v] of fields(bytes)) if(field===7)graph=v;
  const raw=new Map(),mm=[];
  for(const [f,v] of fields(graph))if(f===5){
    let name='',val,kind;
    const numbers=[];
    for(const [tag,data] of fields(v)){
      if(tag===8)name=utf8.decode(data);
      if(tag===2)kind=data;
      if(tag===9)val=data;
      if(tag===4){
        const view=new DataView(data.buffer,data.byteOffset,data.byteLength);
        for(let i=0;i<data.length;i+=4)numbers.push(view.getFloat32(i,true));
      }
      if(tag===5){
        if(typeof data==='number')numbers.push(data);
        else for(let i=0;i<data.length;i++){
          let n=data[i]&127,shift=7;
          while(data[i]&128){if(++i===data.length||shift>=31)fail();n|=(data[i]&127)<<shift;shift+=7}
          numbers.push(n);
        }
      }
    }
    if(numbers.length)val=numbers.length===1?numbers[0]:Float32Array.from(numbers);
    // Node's Buffer.slice() shares the backing store. Copy just this tensor
    // so the cache and a fresh fetch have identical alignment and length.
    if(kind===1&&val instanceof Uint8Array)val=new Float32Array(Uint8Array.from(val).buffer);
    if(name.startsWith('onnx::MatMul_')&&name.endsWith('_quantized'))mm.push(name.slice(0,-10));
    raw.set(name,val);
  }
  if(mm.length!==72)fail();
  const quant=name=>{
    const data=raw.get(name+'_quantized'),z=raw.get(name+'_zero_point'),s=raw.get(name+'_scale');
    if(!data||(!(s?.length&&s.length===z?.length)&&!(s>0&&Number.isInteger(z))))fail();
    return {data,z,s};
  };
  const names=['attention.self.query','attention.self.key','attention.self.value','attention.output.dense','intermediate.dense','output.dense'];
  const matrices=new Map(mm.map((key,i)=>['encoder.layer.'+Math.floor(i/6)+'.'+names[i%6],quant(key)]));
  const table=quant('embeddings.word_embeddings.weight');
  const pos=quant('embeddings.position_embeddings.weight'),typ=quant('embeddings.token_type_embeddings.weight');
  const positions=Float32Array.from(pos.data,(v,i)=>(v-pos.z)*pos.s+(typ.data[i%384]-typ.z)*typ.s);
  const gamma=raw.get('embeddings.LayerNorm.weight'),beta=raw.get('embeddings.LayerNorm.bias');
  if(table.data.length!==250037*384||positions.length!==512*384||gamma.length!==384)fail();
  function embeddings(sequences){
    const count=sequences.reduce((n,x)=>n+x.length,0);
    const padded=(count+3)&~3;
    const x=new Float32Array(384*padded),bounds=new Uint32Array(padded*2);
    let offset=0;
    for(const seq of sequences){
      if(!seq.length||seq.length>512)fail();
      for(let j=0;j<seq.length;j++){
        const token=seq[j];
        if(!(token>=0&&token<250037))fail();
        const a=(offset+j)*384;
        let sum=0,sq=0;
        for(let k=0;k<384;k++){
          const v=(table.data[token*384+k]-table.z)*table.s+positions[384*j+k];
          x[a+k]=v;sum+=v;sq+=v*v;
        }
        const mean=sum/384,inv=1/Math.sqrt(Math.max(0,sq/384-mean*mean)+1e-12);
        for(let k=0;k<384;k++)x[a+k]=(x[a+k]-mean)*inv*gamma[k]+beta[k];
        bounds[2*(offset+j)]=offset;bounds[2*(offset+j)+1]=seq.length;
      }
      offset+=seq.length;
    }
    for(let i=count;i<padded;i++){bounds[i*2]=i;bounds[i*2+1]=1}
    return {x,bounds,count:padded};
  }
  function layer(params,branch,index){
    const prefix='encoder.layer.'+index+'.';
    const target=branch+'.'+prefix;
    function vector(key){
      const base=raw.get(prefix+key),delta=params[target+key];
      if(!base)fail();
      return delta?base.map((v,i)=>v+delta[i]):base;
    }
    function matrix(key){
      const {data,s,z}=matrices.get(prefix+key);
      const b=vector(key+'.bias'),n=b.length,k=data.length/n;
      const d=params[target+key+'.weight'],steps=params[target+key+'.weight.step'];
      const w=new Float32Array(data.length);
      if(s.length!==n||z.length!==n)fail();
      if(d){
        if(!steps||steps.length!==n||d.length!==w.length)fail();
        for(let i=0,p=0;i<k;i++)for(let j=0;j<n;j++,p++)w[p]=(data[p]-z[j])*s[j]+d[j*k+i]*steps[j];
      }else{
        for(let i=0,p=0;i<k;i++)for(let j=0;j<n;j++,p++)w[p]=(data[p]-z[j])*s[j];
      }
      return {k,n,b,w};
    }
    function norm(name){return {g:vector(name+'.weight'),b:vector(name+'.bias')}}
    return {fc:names.map(matrix),att:norm('attention.output.LayerNorm'),out:norm('output.LayerNorm')};
  }
  return {embeddings,layer};
}

function tokenizer(bytes) {
  const info=JSON.parse(utf8.decode(bytes));
  if(info.model.type!=='Unigram'||info.model.unk_id!==3)fail();
  const vocab=new Map(),scores=new Float32Array(info.model.vocab.length);
  let min=-10,max=1;
  for(let i=0;i<scores.length;i++){
    const [s,q]=info.model.vocab[i];vocab.set(s,i);scores[i]=q;
    min=Math.min(min,q-10);max=Math.max(max,s.length);
  }
  const special=new Map(info.added_tokens.map(t=>[t.content,t.id]));
  function segment(word,a,ids,offsets){
    const chars=['▁'],origin=[a];
    for(const cluster of word.matchAll(/\P{M}\p{M}*|\p{M}+/gu)){
      const n=Array.from(cluster[0]).length;
      const norm=Array.from(cluster[0].normalize('NFKC'));
      for(let i=0;i<norm.length;i++){chars.push(norm[i]);origin.push(a+Math.min(i,n-1))}
      a+=n;
    }
    const n=chars.length;
    const best=new Float64Array(n+1).fill(-Infinity),prev=new Uint32Array(n+1),tokens=new Uint32Array(n+1);
    best[0]=0;
    for(let i=0;i<n;i++){
      let piece='';
      for(let j=i;j<Math.min(n,i+max);j++){
        piece+=chars[j];
        const id=vocab.get(piece);
        if(id===undefined&&i!==j)continue;
        const q=best[i]+(id===undefined?min:scores[id]);
        if(q>best[j+1]){best[j+1]=q;prev[j+1]=i;tokens[j+1]=id??3}
      }
    }
    const start=ids.length;
    let last=-1;
    for(let end=n;end>0;end=prev[end]){
      const token=tokens[end];
      if(last===3&&token===3)offsets.at(-1)[0]=origin[prev[end]];
      else{ids.push(token);offsets.push([origin[prev[end]],origin[end-1]+1])}
      last=token;
    }
    for(let j=start,k=ids.length-1;j<k;j++,k--){
      [ids[j],ids[k]]=[ids[k],ids[j]];[offsets[j],offsets[k]]=[offsets[k],offsets[j]];
    }
  }
  return function encode(text) {
    const ids=[],offsets=[];
    let a=0;
    for(const chunk of text.split(/(<s>|<\/s>|<unk>|<mask>|<pad>|\s+)/u)){
      const length=Array.from(chunk).length;
      if(special.has(chunk)){ids.push(special.get(chunk));offsets.push([a,a+length])}
      else if(chunk&&!/^\s/u.test(chunk))segment(chunk,a,ids,offsets);
      a+=length;
    }
    return {ids,offsets};
  };
}

const MAX=768;
async function kernel(bytes){
  const {instance}=await WebAssembly.instantiate(bytes,{});
  const vm=instance.exports;
  const start=vm.reserve((MAX*384*10+1536*384+8192)*4);
  if(!start)throw Error('workspace');
  const a=start,buf=i=>a+i*MAX*384*4;
  const q=buf(1),k=buf(2),v=buf(3),tmp=buf(4),meta=buf(9),w=buf(10),b=w+1536*384*4;
  function copy(off,src){new Float32Array(vm.memory.buffer,off,src.length).set(src)}
  function cues(text,effects=false){
    const bytes=new TextEncoder().encode(text),limit=32768;
    if(bytes.length>MAX*384*4)fail();
    new Uint8Array(vm.memory.buffer,a,bytes.length).set(bytes);
    const n=vm.cues(a,bytes.length,q,limit,effects);
    if(n>limit)fail();
    const data=new Uint32Array(vm.memory.buffer,q,n*4);
    return Array.from({length:n},(_,i)=>({start:data[4*i],end:data[4*i+1],bits:data[4*i+2],section:data[4*i+3]}));
  }
  function compute({x,bounds,count},layer){
    copy(a,x);
    new Uint32Array(vm.memory.buffer,meta,bounds.length).set(bounds);
    function project(src,dst,{k,n,w:weights,b:bias},activate=0){
      copy(w,weights);copy(b,bias);vm.dense(src,w,b,dst,count,k,n,activate);
    }
    function residual({g,b:bias}){
      copy(w,g);copy(b,bias);vm.residual(a,q,w,b,count);
    }
    for(let i=0;i<12;i++){
      const {fc,att,out}=layer(i);
      project(a,q,fc[0]);project(a,k,fc[1]);project(a,v,fc[2]);
      vm.attend(q,k,v,tmp,meta,count);
      project(tmp,q,fc[3]);residual(att);
      project(a,tmp,fc[4],1);project(tmp,q,fc[5]);residual(out);
    }
    return new Float32Array(vm.memory.buffer,a,x.length).slice();
  }
  return {cues,compute};
}
async function create({wasm,upstream,weights,config,device,progress=()=>{}}) {
  const cpu=await kernel(wasm);
  const base=foundation(upstream.encoder);
  const encode=tokenizer(upstream.tokenizer);
  const params=parameters(weights);
  for(const [branch,n] of Object.entries({tag:config.span.layers,pi:config.pi.layers,
    intent:config.span.intent?.layers||0,mentions:config.span.references?.layers||0})){
    for(let i=0;i<12;i++){
      const active=!!params[branch+'.encoder.layer.'+i+'.attention.self.query.weight'];
      if(active!==(i>=12-n))fail();
    }
  }
  let gpu;
  if(device!=='cpu'&&root.DereGPU&&root.navigator?.gpu){
    try{gpu=await root.DereGPU.open(MAX)}catch{progress({phase:'fallback',device:'cpu'})}
  }
  async function forward(branch,seqs,consume){
    let i=0;
    while(i<seqs.length){
      let j=i,sum=0;
      while(j<seqs.length&&sum+seqs[j].length<=MAX)sum+=seqs[j++].length;
      if(j===i)fail();
      const data=base.embeddings(seqs.slice(i,j));
      let y;
      const layer=t=>base.layer(params,branch,t);
      if(gpu){
        try{
          y=await gpu.compute(data,layer);
          if(!y.every(Number.isFinite))throw Error('gpu');
        }catch{
          gpu.close();gpu=null;progress({phase:'fallback',device:'cpu'});
        }
      }
      if(!gpu)y=cpu.compute(data,layer);
      if(!y.every(Number.isFinite))throw Error('inference');
      for(let offset=0;i<j;i++){
        const end=offset+seqs[i].length*384;
        consume(y.subarray(offset,end),i);offset=end;
      }
    }
  }
  return {encode,params,config,forward,cues:cpu.cues,get device(){return gpu?'webgpu':'cpu'}};
}
root.DereCompute=Object.freeze({create,tokenizer,parameters,foundation});
})(globalThis);
