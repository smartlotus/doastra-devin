"""New prospective supervisor route; reuse original ownership/STOP/publication."""
import argparse
import json
import os
from pathlib import Path
import shutil
import tarfile
from . import remaining
from research.mx_kaggle_20261026.private_exchange001 import runtime as original
from research.mx_kaggle_20261026.private_exchange001.binding import installed_worker
from research.mx_kaggle_20261026.private_exchange001.mailbox import MXDriveContents

PACKAGE='research.mx_kaggle_20261026.private_exchange001.launch008_remaining_eval002'

def archive_run(run,archive,min_free):
    """Small new result archive; exact full capsules stay in original Drive objects."""
    run=Path(run);archive=Path(archive);staged=remaining.read(run/'STAGED.json')
    omitted={f'training/{a}/step0250.pt' for a in ['C0','C1']}
    for arm in ['C0','C1']:
        p=run/f'training/{arm}/step0250.pt';digest,size=remaining.CAPSULES[arm]
        remaining.require_hash(p,digest)
        if p.stat().st_size!=size:raise ValueError('Capsule changed before final reference archive')
    remaining.write(run/'CHECKPOINT_EXTERNAL_REFS.json',dict(
        schema='mx.remaining-eval.external-full-capsules001',refs=staged['checkpoint_refs'],
        omission='Original immutable full capsules remain required for restoration; fetch and verify before use'))
    files=[]
    for p in sorted(run.rglob('*')):
        rel=p.relative_to(run)
        if 'private' in rel.parts:continue
        if p.is_symlink():raise ValueError('Symlink refused')
        if not p.is_file() or rel.as_posix() in omitted:continue
        if p.suffix=='.pt':raise ValueError('Unexpected historical tensor in new run')
        files.append(p)
    if shutil.disk_usage(archive.parent).free<sum(p.stat().st_size for p in files)+min_free+64*1024**2:
        raise ValueError('Original storage floor still required')
    with tarfile.open(archive,'x') as output:
        for p in files:output.add(p,arcname='run/'+p.relative_to(run).as_posix(),recursive=False)
    return dict(bytes=archive.stat().st_size,sha256=remaining.sha(archive),members=len(files),
                checkpoint_storage='PINNED_ORIGINAL_EXTERNAL_FULL_CAPSULES')

def validate(config,expected):
    cfg,job=original.validate(config,expected)
    revision=cfg['remaining_eval_revision']
    if revision['runtime_sha256']!=remaining.sha(__file__) or revision['remaining_sha256']!=remaining.sha(remaining.__file__):
        raise ValueError('Prospective source admission mismatch')
    if cfg['wall_seconds']>4800 or cfg['publication_seconds']!=600 or cfg['stop_grace_seconds']!=600:
        raise ValueError('New bounded tranche must remain within original 4800s provider envelope')
    if cfg['endpoint']==remaining.OLD_ENDPOINT:raise ValueError('Closed008 may not be reopened')
    restore=revision['restore']
    if set(restore)!={'evidence','terminal','packet','c0','c1'}:raise ValueError('Exact restored input paths required')
    return cfg,job

def worker(config,expected):
    cfg,job=validate(config,expected)
    from research.act_time_mix_20261021.formal_v1.cloud_entry import linux_identity
    from mx_io_common import bounded
    admission=remaining.read(Path(cfg['control'])/'SUPERVISOR_OWNER.json')
    if admission['owner']!=linux_identity(os.getppid()) or admission['config_sha256']!=expected:
        raise ValueError('Exact owning supervisor required')
    import time
    seconds=admission['science_deadline_monotonic']-time.monotonic()
    if seconds<=0:raise TimeoutError('Original deadline exhausted')
    with bounded(seconds),installed_worker(lambda store:MXDriveContents(store,cfg['logical_base'],cfg['boot_id'])):
        staged=remaining.prepare(**cfg['remaining_eval_revision']['restore'],output=job['run_root'],endpoint=cfg['endpoint'])
        derived=dict(job,resume=True)
        target=Path(cfg['control'])/'REMAINING_JOB.json';remaining.write(target,derived)
        result=remaining.execute(target,remaining.sha(target),staged['stage_sha256'],cfg['preparation'])
    remaining.write(Path(cfg['control'])/'WORKER_RETURN.json',dict(result=result))
    return result

def supervise(config,expected):
    validate(config,expected)
    # Original supervisor validates all original seals, refuses existing run,
    # owns child identity/deadlines, closes it, and archives the new run only.
    process=original.subprocess;old_archive=original.archive_run
    class Routing:
        def __getattr__(self,key):return getattr(process,key)
        def Popen(self,argv,**kwargs):
            argv=list(argv)
            if argv[2:5]!=['-m','research.mx_kaggle_20261026.private_exchange001.runtime','worker']:
                raise ValueError('Unexpected child route')
            argv[3]=PACKAGE+'.runtime'
            return process.Popen(argv,**kwargs)
    original.subprocess=Routing();original.archive_run=archive_run
    try:return original.supervise(config,expected)
    finally:original.subprocess=process;original.archive_run=old_archive

def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['worker','supervise'])
    p.add_argument('--config',required=True);p.add_argument('--sha256',required=True);a=p.parse_args()
    result=(worker if a.phase=='worker' else supervise)(a.config,a.sha256)
    print(json.dumps(result))
    return 0 if a.phase=='worker' or result.get('terminal_provider_commit') and result.get('child_returncode')==0 else 2
if __name__=='__main__':raise SystemExit(main())
