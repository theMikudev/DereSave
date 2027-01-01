"""Read only local publisher credentials. Never packaged into the service or web app."""
from pathlib import Path
import os,re
ROOT=Path(__file__).resolve().parents[1]
def secret(name,optional=False):
    if name not in {'MODELSCOPE_TOKEN','MODELSCOPE_READ_TOKEN','MODELSCOPE_ADMIN_TOKEN','HF_UPLOAD_TOKEN'}:raise ValueError('Unknown credential')
    value=os.getenv(name,'')
    path=ROOT/'.env'
    if path.is_file() and not path.is_symlink() and path.stat().st_size<=16384:
        raw=path.read_bytes()
        encoding='utf-16' if raw[:2] in (b'\xff\xfe',b'\xfe\xff') else 'utf-8-sig'
        for line in raw.decode(encoding).splitlines():
            field,sep,item=line.partition('=')
            if sep and field.strip()==name and item.strip():
                value=item.strip().strip('"\'').strip()
    if not value and optional:return None
    if not re.fullmatch(r'[A-Za-z0-9._~-]{16,512}',value):
        raise SystemExit('Missing or malformed '+name+' in the local .env file')
    return value
if __name__=='__main__':
    for name in ('MODELSCOPE_TOKEN','MODELSCOPE_READ_TOKEN','MODELSCOPE_ADMIN_TOKEN','HF_UPLOAD_TOKEN'):
        try:print(name, 'configured' if secret(name,True) else 'empty')
        except (SystemExit,UnicodeError):print(name,'invalid format')
