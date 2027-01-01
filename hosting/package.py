"""Bundle the allowlisted runtime sources without credentials, data or checkpoints."""
from pathlib import Path
import zipfile, re
BASE=Path(__file__).resolve().parents[1]
DEST=BASE/'ModelScope-Upload'
def files():
    for name in ('app.py','storage.py','portable.py','playground.py'):
        yield name,(BASE/'hosting'/name).read_bytes()
    for name in ('Cargo.toml','Cargo.lock','src/main.rs','src/typography.rs','src/permissions.rs','src/bin/context.rs'):
        yield 'text-view/'+name,(BASE/'text-view'/name).read_bytes()
    for mod in ('core','encoder','semantics','align','verify_task','skill_model','intent','references','role_encoder','linkage','context_memory','role_router','reference_agreement','pi_model','text_views','paragraphs','impact','guard'):
        path=BASE/'lab'/(mod+'.py')
        code=path.read_text('utf8')
        if mod=='core':
            code=code[:code.index('from catalog import')]+code[code.index('LABELS='):]
        if mod=='guard':code=code[:code.index('def document(path):')]
        if mod=='verify_task':code=code[:code.index('def dataset(')]
        if mod=='encoder':code=code[:code.index('def classifier(')]
        yield 'lab/'+path.name,code.encode()
    code=(BASE/'lab'/'align_data.py').read_text('utf8')
    yield 'lab/align_data.py',('import re\n'+code[code.index('def canonical('):code.index('def examples(')]).encode()
def package():
    data=list(files())
    for name,payload in data:
        if name.endswith('.py'):compile(payload,name,'exec')
        if b'-----BEGIN PRIVATE KEY' in payload:raise ValueError('Unexpected key material')
    target=DEST/'Dockerfile'
    template=(BASE/'hosting/Dockerfile.in').read_text('utf8')
    inline=[]
    for name,payload in data:
        source=payload.decode('utf8').replace('\r\n','\n').rstrip('\n')
        if 'DERE_END' in source:raise ValueError('Delimiter collision')
        inline.append("COPY <<'DERE_END' /src/"+name+'\n'+source+'\nDERE_END')
    text=template.replace('# RUNTIME_SOURCES','\n'.join(inline))
    assert 'runtime.tar.gz' not in text
    assert 'COPY <<' in text and 'ADD ' not in text
    assert len(set(m[0] for m in entries(text)))==len(data)
    for (name,payload),(n,body) in zip(data,entries(text),strict=True):
        assert name==n and payload.decode('utf8').replace('\r\n','\n').rstrip('\n')==body
    target.write_text(text.rstrip()+'\n','utf8',newline='\n')
    with zipfile.ZipFile(BASE/'ModelScope-Upload.zip','w',zipfile.ZIP_DEFLATED) as z:
        for name in ('README.md','Dockerfile'):z.write(DEST/name,name)
    print(len(data),'sources in one Dockerfile,',target.stat().st_size,'bytes',DEST)
def entries(text):
    return re.findall(r"^COPY <<'DERE_END' /src/([^\n]+)\n(.*?)\nDERE_END$",text,flags=re.M|re.S)
if __name__=='__main__':package()
