"""Verify the official private deployment from a local publisher session."""
import os,requests,sys
from pathlib import Path
from access import secret
from studio_status import call,redact
from urllib.parse import urlsplit
HOST='ninodev-deresave.ms.fun'
ENDPOINT='https://studio-ninodev-deresave.api-inference.modelscope.ai'
def check():
    record=call()
    address=record['host']
    if (urlsplit(address if '://' in address else 'https://'+address).hostname!=HOST or record['visibility']!='private'
        or record['sdk_type']!='docker'):raise SystemExit('Wrong deployment')
    print('Studio:',record['status'])
    if record['status'] not in ('Running','Deploying','Ready'):return
    key=secret('MODELSCOPE_READ_TOKEN')
    r=requests.get(ENDPOINT+'/',headers={'Authorization':'Bearer '+key},allow_redirects=False,timeout=25)
    print('Private gateway:',r.status_code)
    if r.status_code==200:
        ok=r.json()=={'service':'DereSave ai','status':'online'}
        print('Service recognized:',ok)
        if ok and '--status' in sys.argv:
            import win32crypt
            path=Path(os.environ['LOCALAPPDATA'])/'DereSave/STUDIO_API_KEY.dpapi'
            shared=win32crypt.CryptUnprotectData(path.read_bytes(),None,None,None,0)[1].hex()
            headers={'Authorization':'Bearer '+key,'X-Studio-Key':shared}
            res=requests.get(ENDPOINT+'/v1/status',headers=headers,allow_redirects=False,timeout=25)
            print('Status HTTP',res.status_code)
            if 'json' in res.headers.get('Content-Type',''):
                v=res.json()
                print({k:v.get(k) for k in ('status','model','version','update_error','busy','default','models') if k in v})
            if res.ok and '--scan' in sys.argv:
                ref=(Path(__file__).resolve().parents[1]/'lab/example.md').read_text('utf8')
                for text in ['Sort the selected notes by title.',ref]:
                    scan=requests.post(ENDPOINT+'/v1/scan',headers=headers,json={'text':text},allow_redirects=False,timeout=100)
                    print('Scan HTTP',scan.status_code)
                    if scan.status_code==200:
                        y=scan.json()
                        print(y.get('status'),len(y.get('findings',[])),y.get('unit'))
                        assert all(0<=f['start']<f['end']<=len(text) for f in y['findings'])
    else:
        try:print(redact(str(r.json().get('Message',r.json().get('error',{}).get('message',''))))[:140])
        except ValueError:pass
if __name__=='__main__':check()
