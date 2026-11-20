"""Exact private backup of this adapter, preserving shared HEAD and index."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import uuid

ROOT=Path(__file__).resolve().parents[3]
BRANCH='codex/colab-execution-maintenance-20261021'
OUT=ROOT/'reports/colab_maintenance_20261021/execution'


def command(*args,data=None,env=None):
    return subprocess.run(args,cwd=ROOT,input=data,env=env,capture_output=True,check=True,timeout=45).stdout


def git(*args,**kwargs):return command('git',*args,**kwargs).decode().strip()
def sha(value):return hashlib.sha256(value).hexdigest()


def main():
    assert json.loads(command('gh','repo','view','smartlotus/doastraforgpt','--json','isPrivate'))['isPrivate']
    assert git('remote','get-url','origin')=='https://github.com/smartlotus/doastraforgpt.git'
    head=git('rev-parse','HEAD');index=Path(git('rev-parse','--git-path','index'))
    if not index.is_absolute():index=ROOT/index
    before=sha(index.read_bytes())
    remote_error=None
    try:
        remote=git('ls-remote','origin','refs/heads/'+BRANCH)
        parent=remote.split()[0] if remote else head
    except (subprocess.CalledProcessError,subprocess.TimeoutExpired) as error:
        remote_error=type(error).__name__
        known=[json.loads(p.read_text()) for p in OUT.glob('BACKUP_*.json')]
        known=[v for v in known if v.get('status')=='VERIFIED_PRIVATE_EXACT_EXECUTION_BACKUP'
               and v.get('branch')==BRANCH and v.get('commit')==v.get('remote_sha')]
        if not known:raise
        # Immutable successful remote receipts establish a safe local parent.
        parent=known[-1]['commit']
        git('cat-file','-e',parent+'^{commit}')
    sources=[p for p in Path(__file__).resolve().parent.iterdir() if p.suffix in {'.py','.ps1','.md'}]
    reports=[OUT/name for name in ('RESULT.md','LOCAL_VERIFICATION.json','CLEAN_SOURCE_VERIFICATION.json',
        'MX_REFERENCES_R4.json','MX_EXECUTION_BINDING_R4_002.json','ACT_REFERENCES_001.json','ACT_EXECUTION_BINDING_001.json',
        'ACT_BINDING_DELIVERY_001.json','ACT_BINDING_SUPERSEDED_001.json',
        'RECOVERY_DEVELOPMENT_BLOCKER_001.json','REPRODUCIBLE_COPY_CLEANUP_001.json',
        'FSYNC_AFTER_RECLAMATION_001.json','recovery_draft_20261022/recovery_case.py')
        if (OUT/name).is_file()]
    reports.append(OUT/'.gitignore')
    entries={p.relative_to(ROOT).as_posix():p.read_bytes() for p in sources+reports}
    assert sum(map(len,entries.values()))<1024**2
    assert all('/private/' not in name and '/validation_' not in name for name in entries)
    temporary=OUT/('validation_index_'+uuid.uuid4().hex)
    env=dict(os.environ,GIT_INDEX_FILE=str(temporary))
    try:
        git('read-tree',parent,env=env)
        for name,content in entries.items():
            blob=git('hash-object','-w','--stdin',data=content)
            git('update-index','--add','--cacheinfo','100644,'+blob+','+name,env=env)
        tree=git('write-tree',env=env)
        commit=git('commit-tree',tree,'-p',parent,data=b'Checkpoint exact finite ACT-TIME and MX execution bindings\n')
        assert set(git('diff-tree','--no-commit-id','--name-only','-r',commit).splitlines())<=set(entries)
        for name,content in entries.items():assert command('git','show',commit+':'+name)==content
        assert git('rev-parse','HEAD')==head and sha(index.read_bytes())==before
        if remote_error:
            local_ref='refs/heads/codex/colab-execution-maintenance-local-20261021'
            git('update-ref',local_ref,commit)
            receipt=dict(status='LOCAL_EXECUTION_CHECKPOINT_REMOTE_PENDING',commit=commit,local_ref=local_ref,
                intended_remote_branch=BRANCH,remote_query_error_type=remote_error,
                parent_from_verified_remote_receipt=parent,shared_HEAD_index_unchanged=True,
                files_sha256={k:sha(v) for k,v in entries.items()},
                retry='python -X utf8 -B scripts/colab_maintenance_20261021/execution/checkpoint.py')
            (OUT/('LOCAL_CHECKPOINT_'+commit[:12]+'.json')).write_text(json.dumps(receipt,indent=2)+'\n')
            print(json.dumps({k:receipt[k] for k in ('status','commit','intended_remote_branch')}))
            return
        git('push','origin',commit+':refs/heads/'+BRANCH)
        actual=git('ls-remote','origin','refs/heads/'+BRANCH).split()[0]
        assert actual==commit
        assert git('rev-parse','HEAD')==head and sha(index.read_bytes())==before
        receipt=dict(status='VERIFIED_PRIVATE_EXACT_EXECUTION_BACKUP',branch=BRANCH,commit=commit,remote_sha=actual,
            shared_HEAD_index_unchanged=True,files_sha256={k:sha(v) for k,v in entries.items()},
            authorization='User project automatic module checkpoint instructions',
            excluded='Validation raw arrays/weights, credentials, private journals, environments and unrelated files')
        (OUT/('BACKUP_'+commit[:12]+'.json')).write_text(json.dumps(receipt,indent=2)+'\n')
        print(json.dumps({k:receipt[k] for k in ('status','branch','commit','remote_sha')}))
    finally:temporary.unlink(missing_ok=True)


if __name__=='__main__':main()
