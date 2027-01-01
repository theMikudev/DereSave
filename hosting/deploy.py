"""Fast-forward only. Push just the generated Dockerfile to the private Studio.
No .env, source checkout, hooks, LFS filters or tokenized remotes.
"""
from pathlib import Path
import os,base64,re,subprocess,tempfile,argparse
from access import ROOT,secret
REMOTE='https://www.modelscope.ai/studios/NinoDev/DereSave.git'
HOST='https://www.modelscope.ai/'
DOCKER=ROOT/'ModelScope-Upload'/'Dockerfile'

class GitError(Exception):pass

def command_env(key,work):
    # Configure the source host for this subprocess only. Do not retain credentials on disk.
    env={k:v for k,v in os.environ.items() if not k.startswith(('GIT_','GCM_','MODELSCOPE_','HF_'))}
    settings={'credential.helper':'','http.followRedirects':'false','http.sslVerify':'true',
              'core.hooksPath':str(work/'no-hooks'),'core.autocrlf':'false',
              'user.name':'DereSave Studio','user.email':'studio@deresave.invalid'}
    if key:
        auth=base64.b64encode(('oauth2:'+key).encode('ascii')).decode('ascii')
        settings['http.'+HOST+'.extraHeader']='Authorization: Basic '+auth
    env.update(GIT_CONFIG_NOSYSTEM='1',GIT_CONFIG_GLOBAL=os.devnull,GIT_TERMINAL_PROMPT='0',
               GIT_CONFIG_COUNT=str(len(settings)),GIT_LFS_SKIP_SMUDGE='1',GCM_INTERACTIVE='Never',LC_ALL='C')
    for i,(k,v) in enumerate(settings.items()):
        env['GIT_CONFIG_KEY_'+str(i)]=k
        env['GIT_CONFIG_VALUE_'+str(i)]=v
    return env

def deploy(source,remote,key,*,push):
    if key and remote!=REMOTE:raise ValueError('Unexpected destination')
    if not key and '://' in str(remote):raise ValueError('Test remote must be local')
    payload=source.read_bytes()
    if (b'FROM rust:' not in payload or b'/src/text-view/Cargo.toml' not in payload or
        b'ADD runtime.tar.gz' in payload or re.search(rb'\b(?:hf_|ms-)[a-zA-Z0-9_-]{18,}',payload)
        or (key and key.encode() in payload)):
        raise ValueError('Unexpected Dockerfile content')
    with tempfile.TemporaryDirectory(prefix='deresave-publish-') as tmp:
        work=Path(tmp)
        env=command_env(key,work)
        def git(*args,stdin=None):
            p=subprocess.run(['git',*args],cwd=work,env=env,input=stdin,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                             timeout=160,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            if p.returncode:
                error=p.stderr.decode('utf8','replace').lower()
                code=next((msg for tag,msg in [
                    ('authentication failed','authentication failed'),('403','write permission missing'),('401','authentication rejected'),
                    ('not found','repository unavailable'),('redirect','redirect blocked'),('non-fast-forward','remote changed'),
                    ('could not resolve','network unavailable'),('ssl','TLS failure'),('timed out','timed out'),
                    ('pre-receive','server declined change'),('rejected','server rejected push')] if tag in error),'status '+str(p.returncode))
                raise GitError(args[0]+': '+code)
            return p.stdout.decode('utf8','replace').strip()
        git('init','--bare','--quiet')
        head=git('ls-remote','--symref',str(remote),'HEAD')
        match=re.search(r'^ref: (refs/heads/[A-Za-z0-9_./-]+)\s+HEAD$',head,re.M)
        if not match:raise GitError('No default branch available')
        ref=match[1]
        git('check-ref-format',ref)
        git('fetch','--no-tags','--depth=1','--quiet',str(remote),ref)
        parent=git('rev-parse','FETCH_HEAD')
        before=git('ls-tree',parent,'--','Dockerfile')
        blob=git('hash-object','-w','--stdin',stdin=payload)
        if before and blob in before:return dict(state='current',branch=ref,commit=parent)
        git('read-tree',parent)
        git('update-index','--add','--cacheinfo','100644,'+blob+',Dockerfile')
        tree=git('write-tree')
        if git('diff-tree','--name-only','-r',parent,tree)!='Dockerfile':raise GitError('Unexpected extra file')
        if not push:return dict(state='ready',branch=ref,commit=parent)
        commit=git('commit-tree',tree,'-p',parent,'-m','Build DereSave CPU runtime from self-contained sources')
        git('push','--quiet',str(remote),commit+':'+ref)
        latest=git('ls-remote',str(remote),ref)
        if not latest.startswith(commit+'\t'):raise GitError('Ref verification failed')
        return dict(state='published',branch=ref,commit=commit)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--push',action='store_true')
    args=p.parse_args()
    try:print(deploy(DOCKER,REMOTE,secret('MODELSCOPE_TOKEN'),push=args.push))
    except GitError as e:raise SystemExit(str(e))
    except (OSError,ValueError,subprocess.SubprocessError) as e:raise SystemExit('Publish failed: '+type(e).__name__)
