"""Read the selected private Studio's deployment metadata without printing credentials."""
from access import secret
import requests,sys,re
from urllib.parse import urlsplit
BASE='https://www.modelscope.ai/openapi/v1/studios/NinoDev/DereSave'
def call():
    r=requests.get(BASE,headers={'Authorization':'Bearer '+secret('MODELSCOPE_TOKEN')},allow_redirects=False,timeout=22)
    if r.status_code!=200:raise SystemExit('ModelScope metadata HTTP '+str(r.status_code))
    obj=r.json()
    if obj.get('success') is False:raise SystemExit('ModelScope metadata unavailable')
    return obj.get('data',obj)
def status(data):
    safe={'status','state','stage','runtime_status','running_status','build_status','sdk_type','port',
          'visibility','updated_at','last_modified','revision','resource_configuration','phase','deploy_status','commit_id','is_private'}
    def check(obj,parent=''):
        if not isinstance(obj,dict):return
        for key,v in obj.items():
            name=key.lower()
            if re.search(r'variable|secret|token|key|env|password|credential|cookie|owner|author|description|license',name):continue
            if name in safe and re.fullmatch(r'[A-Za-z0-9._ +:/-]{1,70}',str(v)):print(parent+key,v)
            elif name in ('url','studio_url','app_url','endpoint','domain','host','access_url','service_url','app_host','application_url','studio_host') and isinstance(v,str):
                address=urlsplit(v if '://' in v else 'https://'+v)
                if address.hostname and address.hostname.endswith(('.modelscope.ai','.modelscope.cn','.ms.show','.ms.fun','.modelscope-apps.com','.modelscope-apps.cn','.modelscope-apps.ai','.modelscope-apps.net')):
                    print(parent+key,'https://'+address.hostname)
            elif isinstance(v,dict):check(v,parent+key+'.')
    check(data)
def redact(line):
    from access import secret
    for name in ('MODELSCOPE_TOKEN','HF_UPLOAD_TOKEN'):
        value=secret(name,True)
        if value:line=line.replace(value,'[private]')
    line=re.sub(r'(?i)https?://\S+|(?:hf_|ms-)[a-zA-Z0-9_-]+|\b[A-Fa-f0-9]{32,}\b','[redacted]',line)
    line=re.sub(r'(?i)\b(?:authorization|token|key|secret|password)\s*[:=]\s*.*','[redacted]',line)
    return line
def logs(kind):
    if kind not in ('build','run'):raise ValueError('Unknown log type')
    res=requests.get(BASE+'/logs/'+kind,headers={'Authorization':'Bearer '+secret('MODELSCOPE_TOKEN')},
                     timeout=(12,28),allow_redirects=False)
    if res.status_code!=200:raise SystemExit('Logs HTTP '+str(res.status_code))
    try:
        log=res.json()
        value=log.get('data',log) if isinstance(log,dict) else log
        if isinstance(value,dict):
            print('Log fields:',list(value)[:10])
            value=value.get('logs',value.get('log',value.get('content',value)))
        if isinstance(value,list):
            value='\n'.join(str(row.get('message',row.get('content',row)) if isinstance(row,dict) else row) for row in value)
        value=str(value)
    except ValueError:value=res.content.decode('utf8','replace')
    text=redact(value.replace('\\n','\n'))
    lines=[line.strip() for line in text.splitlines() if line.strip()]
    summary=[s for s in lines if re.match(r'^\d{4}-|^#\d',s) and re.search('error|failed|cannot |could not |not found|not exist|unknown |^failed|invalid|unable |not support',s,re.I)]
    seen=set()
    for line in (summary[-6:]+lines[-6:]):
        if line not in seen:print(line[:230]);seen.add(line)
def restart(data):
    if data['visibility']!='private' or data['sdk_type']!='docker':raise SystemExit('Unexpected Studio configuration')
    if data.get('status') in ('Building','Deploying'):raise SystemExit('Build already in progress')
    r=requests.post(BASE+'/deploy',headers={'Authorization':'Bearer '+secret('MODELSCOPE_TOKEN')},
                    allow_redirects=False,timeout=35)
    if r.status_code not in (200,201,202) or r.json().get('success') is False:
        raise SystemExit('Deployment failed, HTTP '+str(r.status_code)+' '+redact(str(r.json().get('message','')))[:140])
    print('Studio deployment requested.')
if __name__=='__main__':
    data=call()
    if '--schema' in sys.argv:print('Available metadata fields:',sorted(k for k in data if re.fullmatch('[a-zA-Z_]{1,40}',k)))
    status(data)
    if "--deploy" in sys.argv:restart(data)
    if "--build" in sys.argv:logs("build")
    if "--run" in sys.argv:logs("run")
    if "--error" in sys.argv:
        msg=(data.get("runtime") or {}).get("error_message") or ""
        print(redact(str(msg))[-940:])
