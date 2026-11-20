"""Exact Windows-consumer checkpoint; never stages shared index or credentials."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
from urllib.request import getproxies
import uuid

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/pusht_dataset192_cloud_20261022'
BRANCH='codex/data192-export-runtime-20261022'


def main():
    env=dict(os.environ);proxy=getproxies().get('https') or getproxies().get('http')
    if proxy:
        if '://' not in proxy:proxy='http://'+proxy
        env.update(HTTPS_PROXY=proxy,HTTP_PROXY=proxy)  # Child CLI processes only.
    def cmd(*args,data=None,extra=None):
        return subprocess.run(args,cwd=ROOT,input=data,env=extra or env,capture_output=True,check=True,timeout=40).stdout
    def git(*args,**kw):return cmd('git',*args,**kw).decode().strip()
    def digest(v):return hashlib.sha256(v).hexdigest()
    assert git('remote','get-url','origin')=='https://github.com/smartlotus/doastraforgpt.git'
    assert json.loads(cmd('gh','repo','view','smartlotus/doastraforgpt','--json','isPrivate'))['isPrivate']
    head=git('rev-parse','HEAD');index=Path(git('rev-parse','--git-path','index'))
    if not index.is_absolute():index=ROOT/index
    index_hash=digest(index.read_bytes());remote=git('ls-remote','origin','refs/heads/'+BRANCH)
    parent=remote.split()[0] if remote else head
    folder=ROOT/'research/pusht_dataset192_cloud_20261022'
    paths=[p for p in folder.iterdir() if p.is_file() and p.suffix in ('.py','.md','.bat')]
    paths += list((ROOT/'plans/pusht_dataset192_cloud_20261022').glob('*.json'))
    paths += [OUT/name for name in ('FINAL_DELIVERY.json','LOCAL_VERIFICATION.json')]
    paths += [OUT/'package003'/name for name in ('DELIVERY.json','SOURCE_PACKET.tar')]
    entries={p.relative_to(ROOT).as_posix():p.read_bytes() for p in paths}
    assert sum(map(len,entries.values()))<8*1024**2
    assert all('/private/' not in name and '/validation_' not in name and '/finite_validation_' not in name for name in entries)
    temp=OUT/('temporary_index_'+uuid.uuid4().hex);local=dict(env,GIT_INDEX_FILE=str(temp))
    try:
        git('read-tree',parent,extra=local)
        for name,content in entries.items():
            blob=git('hash-object','-w','--stdin',data=content)
            git('update-index','--add','--cacheinfo','100644,'+blob+','+name,extra=local)
        tree=git('write-tree',extra=local)
        commit=git('commit-tree',tree,'-p',parent,data=b'Checkpoint DATA192 CPU export source and scoped local qualification\n')
        for name,content in entries.items():assert cmd('git','show',commit+':'+name)==content
        assert git('rev-parse','HEAD')==head and digest(index.read_bytes())==index_hash
        git('push','origin',commit+':refs/heads/'+BRANCH)
        observed=git('ls-remote','origin','refs/heads/'+BRANCH).split()[0];assert observed==commit
        assert git('rev-parse','HEAD')==head and digest(index.read_bytes())==index_hash
        value=dict(status='VERIFIED_PRIVATE_EXACT_WINDOWS_DELIVERY',commit=commit,remote_sha=observed,branch=BRANCH,
            shared_HEAD_index_unchanged=True,files_sha256={k:digest(v) for k,v in entries.items()},
            excluded='Credentials, private sessions, raw model/data/environment bytes, unrelated owner work',
            authorization='User project standing exact module checkpoint backup')
        (OUT/('BACKUP_'+commit[:12]+'.json')).write_text(json.dumps(value,indent=2)+'\n')
        print(json.dumps({k:value[k] for k in ('status','commit','remote_sha','branch')}))
    finally:temp.unlink(missing_ok=True)


if __name__=='__main__':main()
