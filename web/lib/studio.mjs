const nowait={'Cache-Control':'private, no-store, max-age=0','X-Content-Type-Options':'nosniff'};
function json(value,status=200,extra={}){
  return Response.json(value,{status,headers:{...nowait,...extra}});
}
async function bodyOf(request,limit){
  if(Number(request.headers.get('content-length'))>limit)throw RangeError();
  const stream=request.body?.getReader();
  if(!stream)throw SyntaxError();
  const buffers=[];
  let size=0;
  try{
    while(true){
      const {done,value}=await stream.read();
      if(done)break;
      size+=value.byteLength;
      if(size>limit){await stream.cancel();throw RangeError()}
      buffers.push(value);
    }
    return JSON.parse(new TextDecoder('utf-8',{fatal:true}).decode(Buffer.concat(buffers)));
  }finally{stream.releaseLock()}
}
function service(){
  const url=process.env.STUDIO_URL,key=process.env.STUDIO_API_KEY,sdk=process.env.MODELSCOPE_READ_TOKEN;
  if(!url||!key||key.length<32)return null;
  try{
    const origin=new URL(url);
    if(origin.protocol!=='https:'||origin.username||origin.password||origin.search||origin.hash||origin.pathname!=='/'||origin.port)return null;
    if(sdk && origin.hostname!=='studio-ninodev-deresave.api-inference.modelscope.ai')return null;
    return {origin,key,sdk};
  }catch{return null}
}
export {json,bodyOf,service};
