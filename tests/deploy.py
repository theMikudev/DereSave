"""Verify the publication flow with a disposable local repository and no credentials."""
import os,subprocess,sys,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'hosting'))
from deploy import deploy,DOCKER,command_env
with tempfile.TemporaryDirectory() as t:
    folder=Path(t)
    origin=folder/'origin'
    def git(*args):
        return subprocess.check_output(['git',*args],cwd=folder,env=command_env(None,folder),
              creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    git('init','-q','--bare','--initial-branch=main',str(origin))
    git('init','-q','--initial-branch=main')
    (folder/'README.md').write_text('User data remains intact.','utf8')
    (folder/'Dockerfile').write_text('FROM scratch\n','utf8')
    git('add','README.md','Dockerfile')
    git('commit','-q','-m','Initial')
    git('push','-q',str(origin),'HEAD:refs/heads/main')
    assert deploy(DOCKER,origin,None,push=False)['state']=='ready'
    result=deploy(DOCKER,origin,None,push=True)
    assert result['state']=='published'
    assert deploy(DOCKER,origin,None,push=True)['state']=='current'
    assert git('-C',str(origin),'show','HEAD:README.md').startswith(b'User data')
    assert git('-C',str(origin),'show','HEAD:Dockerfile')==DOCKER.read_bytes()
    print('Local Git dry run, push, readback, repeat and preserved README OK')
