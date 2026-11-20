"""One mounted-reference restore/validation/save, zero optimizer/native calls."""
import argparse
import math
from pathlib import Path
import time

from research.pusht_formal_act_20261024.portable_unit.manifest import atomic,read,sha,digest

SCOPE='B1_SEGMENT003_MOUNTED_REFERENCE_QUAL001'
ROLE='QUALIFIED_REFERENCE_ONLY'


def resolve(root, pin):
    matches=[p for p in Path(root).rglob('B1_REFERENCE.json') if sha(p)==pin['reference_sha256']]
    if len(matches)!=1:raise ValueError('One exact qualified reference mount required')
    path=matches[0];reference=read(path);capsule=path.with_name('state.pt')
    if (reference['schema']!='b1.qualified-reference.v1' or reference['role']!=ROLE
            or reference['scope']!=SCOPE or reference['formal_predecessor'] is not False
            or reference['formal_updates']!=0 or reference['step']!=2 or reference['sampled_windows']!=8
            or reference['target_runtime_revision_sha256']!=pin['target_runtime_revision_sha256']
            or (reference['capsule_sha256'],reference['capsule_bytes'])!=
               (pin['capsule_sha256'],pin['capsule_bytes'])
            or not capsule.is_file() or capsule.is_symlink()
            or capsule.stat().st_size!=pin['capsule_bytes'] or sha(capsule)!=pin['capsule_sha256']):
        raise ValueError('Actual mounted reference identity/bytes differ')
    return dict(reference=str(path),capsule=str(capsule),pin=pin)


def run(dataset, resolved, output):
    from .gpu_qualification import owner,fingerprints,FIELDS,SCOPE as ORIGINAL_SCOPE
    from .segment_backend import Backend
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    started=time.monotonic();me=owner()
    info=dict(scope=SCOPE,owner=me,construction_attempts=0,restore_returns=0,
        validation_attempts=0,validation_returns=0,save_returns=0,
        optimizer_calls=0,formal_updates=0,native_calls=0,automatic_replay=False)
    atomic(output/'INTENT.json',info)
    def check():
        if (output/'STOP').exists() or time.monotonic()-started>=1770:
            raise RuntimeError('Scoped STOP or save reserve reached')
    try:
        resolved=read(resolved);pin=resolved['pin']
        actual=resolve(Path(resolved['reference']).parent,pin)
        if actual!=resolved:raise ValueError('Resolved reference changed')
        reference=read(actual['reference'])
        if (reference['identity']!=digest(ORIGINAL_SCOPE)
                or reference['model']!=dict(id='qualification',dose=30,seed=886102)
                or reference['original_owner']['boot_id']==me['boot_id']):
            raise ValueError('Distinct VM and original engineering identity required')
        atomic(output/'REFERENCE.json',reference)
        check();info['construction_attempts']=1;atomic(output/'CONSTRUCTION_STARTED.json',info)
        backend=Backend(dataset,reference['model'],reference['identity'],qualification=True)
        if backend.platform!=reference['runtime']:raise ValueError('Original qualified runtime differs')
        atomic(output/'RUNTIME.json',backend.platform)
        check()
        if backend.restore(actual['capsule'],pin['capsule_sha256'])!=2:
            raise ValueError('Reference step changed')
        if fingerprints(actual['capsule'])!=reference['field_fingerprints']:
            raise ValueError('Mounted complete-state reference differs')
        info['restore_returns']=1;atomic(output/'RESTORED.json',info)
        check();info['validation_attempts']=1;atomic(output/'VALIDATION_STARTED.json',info)
        l1=backend.validate()
        if not math.isfinite(l1):raise ValueError('Validation returned nonfinite metric')
        info['validation_returns']=1;atomic(output/'VALIDATION_RESULT.json',dict(l1=l1,step=2))
        check()
        capsule=backend.save(output/'state.pt',backend.prior_elapsed+time.monotonic()-started)
        info['save_returns']=1
        saved=fingerprints(output/'state.pt')
        # Validation may advance RNG. It must never train or change the sampler,
        # model, optimizer, recipe or step; the host checks full saved RNG too.
        if any(saved[k]!=reference['field_fingerprints'][k] for k in FIELDS if k!='rng'):
            raise ValueError('Restore/validation changed training state')
        if (output/'STOP').exists() or time.monotonic()-started>=1800:
            raise RuntimeError('Scoped STOP or worker deadline during save')
        atomic(output/'QUALIFICATION.json',dict(scope=SCOPE,
            status='MOUNTED_REFERENCE_LOCAL_PASS_NOT_FORMAL_ADMISSION',capsule=capsule,
            field_fingerprints=saved,validation_l1=l1,reference_sha256=pin['reference_sha256'],
            target_runtime_revision_sha256=pin['target_runtime_revision_sha256'],
            formal_updates=0,optimizer_calls=0,native_calls=0,provider_persistence_verified=False))
        info['status']='COMPLETE'
    except BaseException as error:
        info.update(status='FAILED_NO_REPLAY',error_type=type(error).__name__)
        raise
    finally:
        info['elapsed_s']=time.monotonic()-started
        atomic(output/'TERMINAL.json',info)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True)
    p.add_argument('--resolved',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();run(a.dataset,a.resolved,a.output)
