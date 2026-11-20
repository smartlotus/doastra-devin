"""Exact scoped private checkpoint using the project's existing independent-index pattern."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import uuid

ROOT=Path(__file__).resolve().parents[2]
BRANCH='codex/act-time-20261021'


def command(*args,data=None,env=None):
    return subprocess.run(args,cwd=ROOT,input=data,env=env,capture_output=True,check=True).stdout


def git(*args,**kwargs):return command('git',*args,**kwargs).decode().strip()
def sha(value):return hashlib.sha256(value).hexdigest()


def main():
    assert json.loads(command('gh','repo','view','smartlotus/doastraforgpt','--json','isPrivate'))['isPrivate']
    assert git('remote','get-url','origin')=='https://github.com/smartlotus/doastraforgpt.git'
    head=git('rev-parse','HEAD');index=Path(git('rev-parse','--git-path','index'))
    if not index.is_absolute():index=ROOT/index
    original_index=sha(index.read_bytes())
    remote=git('ls-remote','origin','refs/heads/'+BRANCH);parent=remote.split()[0] if remote else head
    entries={}
    for directory in ('research','plans','reports'):
        for path in (ROOT/directory/'act_time_20261021').iterdir():
            if path.is_file() and (path.suffix in ('.py','.md','.json') or path.name=='.gitignore') and not path.name.startswith('BACKUP_'):
                entries[path.relative_to(ROOT).as_posix()]=path.read_bytes()
    assert sum(map(len,entries.values()))<1024**2
    temporary=ROOT/'reports/act_time_20261021'/('local_index_'+uuid.uuid4().hex)
    env=dict(os.environ,GIT_INDEX_FILE=str(temporary))
    try:
        git('read-tree',parent,env=env)
        for name,data in entries.items():
            blob=git('hash-object','-w','--stdin',data=data)
            git('update-index','--add','--cacheinfo','100644,'+blob+','+name,env=env)
        tree=git('write-tree',env=env)
        commit=git('commit-tree',tree,'-p',parent,data=b'Implement native ACT temporal serving and real-input portable inference preparation\n')
        assert set(git('diff-tree','--no-commit-id','--name-only','-r',commit).splitlines())<=set(entries)
        for name,data in entries.items():assert command('git','show',commit+':'+name)==data
        assert git('rev-parse','HEAD')==head and sha(index.read_bytes())==original_index
        git('push','origin',commit+':refs/heads/'+BRANCH)
        observed=git('ls-remote','origin','refs/heads/'+BRANCH).split()[0];assert observed==commit
        assert git('rev-parse','HEAD')==head and sha(index.read_bytes())==original_index
        value=dict(status='VERIFIED_PRIVATE_SCOPED_CHECKPOINT',commit=commit,remote_sha=observed,branch=BRANCH,
            shared_HEAD_unchanged=True,shared_index_unchanged=True,files_sha256={k:sha(v) for k,v in entries.items()},
            excluded='Raw RGB/NPZ, model weights, environment, credentials, local archives and unrelated changes',
            authority='User AGENTS automatic private checkpoint backup; existing .ops/PROTOCOL independent-index mapping')
        (ROOT/'reports/act_time_20261021'/('BACKUP_'+commit[:12]+'.json')).write_text(json.dumps(value,indent=2)+'\n')
        print(json.dumps({k:value[k] for k in ('status','commit','remote_sha','branch')}))
    finally:temporary.unlink(missing_ok=True)


if __name__=='__main__':main()
