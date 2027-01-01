// WebGPU backend. Inputs are already tokenized. No code, URLs or shader text
// are derived from user input. All 12 encoder layers stay on the device.
(function(root) {
'use strict';
function projection(k,n,activate){
  return `
  @group(0) @binding(0) var<storage, read> x: array<vec4f>;
  @group(0) @binding(1) var<storage, read> w: array<vec4f>;
  @group(0) @binding(2) var<storage, read> b: array<vec4f>;
  @group(0) @binding(3) var<storage, read_write> y: array<vec4f>;
  var<workgroup> a: array<vec4f,64>;
  var<workgroup> r: array<vec4f,256>;
  const K=${k/4}u;
  const N=${n/4}u;
  @compute @workgroup_size(8,8)
  fn main(@builtin(global_invocation_id) id:vec3u, @builtin(local_invocation_id) lid:vec3u) {
    var s=b[id.x];
    let j=lid.y*8u+lid.x;
    for(var i=0u;i<K;i+=8u){
      a[j]=x[id.y*K+i+lid.x];
      for(var h=0u;h<4u;h++){r[j+h*64u]=w[(i*4u+lid.y+8u*h)*N+id.x];}
      workgroupBarrier();
      for(var l=0u;l<8u;l++){
        let f=a[lid.y*8u+l];
        let t=l*32u+lid.x;
        s=s+f.x*r[t]+f.y*r[t+8u]+f.z*r[t+16u]+f.w*r[t+24u];
      }
      workgroupBarrier();
    }
    ${activate?'s=0.5*s*(vec4f(1.0)+tanh(0.79788456*s*(vec4f(1.0)+0.044715*s*s)));':''}
    y[id.y*N+id.x]=s;
  }`;
}
const normal=`
  @group(0) @binding(0) var<storage, read_write> x: array<vec4f>;
  @group(0) @binding(1) var<storage, read> y: array<vec4f>;
  @group(0) @binding(2) var<storage, read> gamma: array<vec4f>;
  @group(0) @binding(3) var<storage, read> beta: array<vec4f>;
  @compute @workgroup_size(32)
  fn main(@builtin(global_invocation_id) id:vec3u) {
    let a=id.x*96u;
    var avg=vec4f(0.0);
    for(var i=0u;i<96u;i++){avg+=x[a+i]+y[a+i];}
    let mean=vec4f(dot(avg,vec4f(1.0/384.0)));
    var sq=vec4f(0.0);
    for(var i=0u;i<96u;i++){let d=x[a+i]+y[a+i]-mean;sq+=d*d;}
    let inv=inverseSqrt(dot(sq,vec4f(1.0/384.0))+1.0e-12);
    for(var i=0u;i<96u;i++){x[a+i]=(x[a+i]+y[a+i]-mean)*inv*gamma[i]+beta[i];}
  }`;
const attention=`
  @group(0) @binding(0) var<storage, read> q: array<vec4f>;
  @group(0) @binding(1) var<storage, read> k: array<vec4f>;
  @group(0) @binding(2) var<storage, read> v: array<vec4f>;
  @group(0) @binding(3) var<storage, read> spans: array<vec2u>;
  @group(0) @binding(4) var<storage, read_write> outp: array<vec4f>;
  @compute @workgroup_size(32)
  fn main(@builtin(global_invocation_id) id:vec3u) {
    let token=id.x/12u;
    let h=(id.x%12u)*8u;
    let a=token*96u+h;
    let span=spans[token];
    var acc:array<vec4f,8>;
    var total=0.0;
    var mx=-1.0e30;
    for(var j=0u;j<span.y;j++){
      let row=(span.x+j)*96u+h;
      var score=0.0;
      for(var i=0u;i<8u;i++){score+=dot(q[a+i],k[row+i]);}
      score*=0.176776695;
      let next=max(score,mx);
      let prev=exp(mx-next);
      let p=exp(score-next);
      total=total*prev+p;
      for(var i=0u;i<8u;i++){acc[i]=acc[i]*prev+p*v[row+i];}
      mx=next;
    }
    for(var i=0u;i<8u;i++){outp[a+i]=acc[i]/total;}
  }`;
async function open(max) {
  const adapter=await navigator.gpu.requestAdapter();
  if(!adapter||adapter.info?.isFallbackAdapter||adapter.isFallbackAdapter)throw Error('adapter');
  const device=await adapter.requestDevice();
  let lost=false;
  device.lost.then(()=>{lost=true});
  device.addEventListener('uncapturederror',e=>{e.preventDefault();lost=true});
  const U=GPUBufferUsage;
  const create=(size,usage=U.STORAGE|U.COPY_DST)=>device.createBuffer({size,usage});
  const size=max*384*4;
  const x=create(size,U.STORAGE|U.COPY_SRC|U.COPY_DST),q=create(size),k=create(size),v=create(size);
  const a=create(size*4),spans=create(max*8);
  const read=create(size,U.MAP_READ|U.COPY_DST);
  async function pipeline(code){
    return device.createComputePipelineAsync({layout:'auto',compute:{module:device.createShaderModule({code}),entryPoint:'main'}});
  }
  let pipes;
  try{
    pipes=await Promise.all([projection(384,384,false),projection(384,1536,true),projection(1536,384,false),
      normal,attention].map(pipeline));
  }catch(e){device.destroy();throw e}
  async function compute({x:input,bounds,count},layer){
    if(lost)throw Error('lost');
    const temps=[];
    let mapped=false,scope=true;
    device.pushErrorScope('validation');
    try{
      device.queue.writeBuffer(x,0,input);
      device.queue.writeBuffer(spans,0,bounds);
      const encoder=device.createCommandEncoder();
      const pass=encoder.beginComputePass();
      const add=data=>{
        const buf=create(data.byteLength);
        temps.push(buf);device.queue.writeBuffer(buf,0,data);return buf;
      };
      function run(index,buffers,columns,rows=1){
        const pipe=pipes[index];
        pass.setPipeline(pipe);
        pass.setBindGroup(0,device.createBindGroup({layout:pipe.getBindGroupLayout(0),
          entries:buffers.map((buffer,binding)=>({binding,resource:{buffer}}))}));
        pass.dispatchWorkgroups(columns,rows);
      }
      function project(src,dst,{w,b,k,n}){
        run(n===1536?1:k===1536?2:0,[src,add(w),add(b),dst],n/32,Math.ceil(count/8));
      }
      for(let i=0;i<12;i++){
        const {fc,att,out}=layer(i);
        project(x,q,fc[0]);project(x,k,fc[1]);project(x,v,fc[2]);
        run(4,[q,k,v,spans,a],Math.ceil(count*12/32));
        project(a,q,fc[3]);run(3,[x,q,add(att.g),add(att.b)],Math.ceil(count/32));
        project(x,a,fc[4]);project(a,q,fc[5]);run(3,[x,q,add(out.g),add(out.b)],Math.ceil(count/32));
      }
      pass.end();
      encoder.copyBufferToBuffer(x,0,read,0,input.byteLength);
      device.queue.submit([encoder.finish()]);
      const validation=await device.popErrorScope();scope=false;
      if(validation)throw validation;
      await read.mapAsync(GPUMapMode.READ,0,input.byteLength);mapped=true;
      const result=new Float32Array(read.getMappedRange(0,input.byteLength)).slice();
      if(lost||!result.some(v=>v!==0))throw Error('lost');
      return result;
    }finally{
      if(scope)await device.popErrorScope();
      if(mapped)read.unmap();
      for(const b of temps)b.destroy();
    }
  }
  return {compute,close(){device.destroy()}};
}
root.DereGPU=Object.freeze({open});
})(globalThis);
