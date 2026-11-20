"""Single-update cross-kernel continuation of the accepted qualification split."""
import argparse
from pathlib import Path
import tarfile
import time
from research.pusht_formal_act_20261024.portable_unit.manifest import atomic, read, sha, digest
from .gpu_qualification import owner, fingerprints, SCOPE as ORIGINAL_SCOPE
from .segment_backend import Backend

SCOPE = 'B1_CROSS_KERNEL_QUAL001'
ARCHIVE_SHA = '1ca15cd579bee61cabf0663f262beb52f1de4478133eb810d44f3d623e45cd75'
SPLIT_SHA = '7367c96c63c5f86fdf1351b4225bc315c099066c7162b5bfd506833a7340784e'
STAGE_SHA = '58ca91fc0abb7cfcb982ee75b7a2bb9440f55961d74ee3279d89f36f9f3032b2'


def stage(archive, destination):
    if sha(archive) != ARCHIVE_SHA:
        raise ValueError('Exact original provider output required')
    destination = Path(destination); destination.mkdir(parents=True, exist_ok=False)
    with tarfile.open(archive) as source:
        for name, size, expected in [('split.pt',145507185,SPLIT_SHA), ('STAGE1.json',1926,STAGE_SHA)]:
            matches = [m for m in source if m.name == 'result/'+name]
            if len(matches) != 1 or not matches[0].isfile() or matches[0].size != size:
                raise ValueError('Original member differs')
            with source.extractfile(matches[0]) as src, (destination/name).open('xb') as dst:
                while block := src.read(1024**2): dst.write(block)
            if sha(destination/name) != expected: raise ValueError('Staged member differs')
    return read(destination/'STAGE1.json')


def run(dataset, archive, output):
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic(); me = owner()
    info = dict(scope=SCOPE, owner=me, construction_attempts=0, update_attempts=0,
                update_returns=0, formal_updates=0, native_calls=0,
                automatic_replay=False, status='STARTED')
    atomic(output/'INTENT.json', info)
    try:
        first = output/'original'
        previous = stage(archive, first)
        if (previous['scope'] != ORIGINAL_SCOPE or previous['actual_updates'] != 2
                or previous['owner']['boot_id'] == me['boot_id']):
            raise ValueError('Distinct VM boot and exact original reference required')
        atomic(output/'PREDECESSOR.json', dict(kernel_id=140710099,version=1,
            archive_sha256=ARCHIVE_SHA,split_sha256=SPLIT_SHA,stage1_sha256=STAGE_SHA,
            original_owner=previous['owner'],current_owner=me))
        if (output/'STOP').exists(): raise RuntimeError('Scoped STOP')
        info['construction_attempts']=1;atomic(output/'CONSTRUCTION_STARTED.json',info)
        backend=Backend(dataset,dict(id='qualification',dose=30,seed=886102),
                        digest(ORIGINAL_SCOPE),qualification=True)
        if backend.platform != previous['runtime']: raise ValueError('Runtime differs')
        atomic(output/'RUNTIME.json',backend.platform)
        if backend.restore(first/'split.pt',SPLIT_SHA) != 1: raise ValueError('Exact split step required')
        atomic(output/'RESTORED.json',dict(step=1,split_sha256=SPLIT_SHA))
        if (output/'STOP').exists(): raise RuntimeError('Scoped STOP')
        info['update_attempts']=1;atomic(output/'UPDATE_STARTED.json',info)
        metrics=backend.update();info['update_returns']=1
        atomic(output/'UPDATE_RESULT.json',metrics)
        capsule=backend.save(output/'step2.pt',backend.prior_elapsed+time.monotonic()-started)
        actual=fingerprints(output/'step2.pt')
        if (actual != previous['fingerprints']
                or {k:v for k,v in metrics.items() if k!='elapsed_s'} != previous['second_metrics']):
            raise ValueError('Cross-kernel state/next-update metrics differ')
        atomic(output/'QUALIFICATION.json',dict(scope=SCOPE,
            status='CROSS_KERNEL_REPLAY_MATCH_NOT_FORMAL_OR_DRIVE_ADMISSION',
            previous_owner=previous['owner'],owner=me,fingerprints=actual,
            metrics_identical=True,capsule=capsule,formal_updates=0,native_calls=0,
            provider_persistence_verified=False,formal_controller_admitted=False))
        info['status']='COMPLETE'
    except BaseException as error:
        info.update(status='FAILED_NO_REPLAY',error_type=type(error).__name__)
        raise
    finally:
        info['elapsed_s']=time.monotonic()-started
        atomic(output/'TERMINAL.json',info)


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True)
    p.add_argument('--archive',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();run(a.dataset,a.archive,a.output)
