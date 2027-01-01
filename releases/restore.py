"""Restore the private checkpoint archive into an empty folder without executing model code."""
from pathlib import Path
import argparse,hashlib,json,re,shutil,urllib.request,zipfile

EXPECTED='beb33810123eb6a9e48a6befd6e3278950b9b1c58e8e6ff814c5076396df65c0'
PREFIX='https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/resolve/e8f8c211226b894fcb81acc59f3b34ba3efd5f42/'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def restore(archive,dest,encoder):
    if sha(archive)!=EXPECTED:raise ValueError('Unexpected archive hash')
    dest.mkdir(parents=True,exist_ok=False)
    with zipfile.ZipFile(archive) as z:
        info=json.loads(z.read('inventory.json'))
        for key,digest in info['sha256'].items():
            out=dest/key
            out.parent.mkdir(parents=True,exist_ok=True)
            url=info['upstream'].get(key)
            if url:
                if not url.startswith(PREFIX):raise ValueError('Unexpected base URL')
                stream=(encoder/url.split('/')[-1]).open('rb') if encoder else urllib.request.urlopen(url,timeout=180)
            else:stream=z.open(key)
            with stream as src,out.open('xb') as f:shutil.copyfileobj(src,f)
            if sha(out)!=digest:raise ValueError('Integrity error for '+key)
    for manifest in sorted((dest/'deresave/models/yandere').glob('*.json')):
        record=json.loads(manifest.read_bytes())
        version=record['version']
        if not re.fullmatch(r'[\d.a-z-]+',version) or version!=manifest.stem:raise ValueError(version)
        for name,meta in record['files'].items():
            source=dest/'deresave/objects'/meta['sha256']
            if source.stat().st_size!=meta['size']:raise ValueError(name)
            target=dest/name if name.startswith('encoder/') else dest/'versions'/version/name
            if target.exists():continue
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(source,target)
        print('Verified',version)
    print('Restored',len(info['sha256']),'objects and manifests under',dest)
if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('archive',type=Path)
    cli.add_argument('destination',type=Path,help='A new directory')
    cli.add_argument('--encoder',type=Path,help='Use a local copy of the exact base files instead of fetching them')
    opt=cli.parse_args()
    restore(opt.archive,opt.destination,opt.encoder)
