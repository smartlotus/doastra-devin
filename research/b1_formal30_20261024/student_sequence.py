"""First formal model to one registered student result on the same assigned VM."""
from pathlib import Path
import os
import sys
from .training_sequence import train_first
from .cold_start import command
from .runtime import create,prepare_child
from .native_contract import prepare as bind_student
from .student_result import publish,closed_child
from .offline_prefix import inputs as verify_offline
from research.pusht_dataset192_cloud_20261022.common import unpack
from research.pusht_formal_act_20261024.portable_unit.manifest import read,sha,atomic
from research.pusht_formal_act_20261024.portable_unit.access_boundary import complete_unit


def reserve_tuple(base,binding,boundary):
    """Single coordinator; retain original provider marker across VM loss.

    This detects this pipeline's existing tuple markers/results. Historical
    exposure disclosure remains an independent pre-assignment requirement.
    """
    base=Path(base);objects=boundary.controlled.objects;model=binding['model']['model_sha256']
    if len(model)!=64 or any(c not in '0123456789abcdef' for c in model):raise ValueError('Actual model SHA required')
    parent=objects.parent
    if not parent or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in parent):
        raise ValueError('Original provider parent identifier required')
    generation='b1student_'+model+'_941001'
    query="'"+parent+"' in parents and trashed = false and name contains '"+generation+"'"
    with complete_unit(boundary):
        response=objects.api.request('GET','https://www.googleapis.com/drive/v3/files',params=dict(
            q=query,pageSize=1000,fields='files(id,name),nextPageToken,incompleteSearch'))
        try:existing=response.json()
        finally:response.close()
    if existing.get('incompleteSearch') or existing.get('nextPageToken') or 'files' not in existing:
        raise ValueError('Tuple search incomplete; do not open root')
    if existing['files']:
        atomic(base/'EXISTING_STUDENT_TUPLE.json',dict(root=941001,model_sha256=model,files=existing['files'],
            action='Reconcile original provider result/opening; never automatically replay'))
        raise ValueError('Existing model/root marker requires original evidence reconciliation')
    marker=base/'STUDENT_DISPATCH.json'
    atomic(marker,dict(root=941001,model_sha256=model,contract_sha256=binding['contract_sha256'],
                      state='RESERVED_NOT_OPENED',historical_disclosure='PRE_ASSIGNMENT_REQUIRED'))
    with complete_unit(boundary):proof=objects.put(marker,generation+'_reserved',4096)
    atomic(base/'STUDENT_DISPATCH_PROVIDER.json',proof)
    return proof


def run(base,python,package):
    base,package=Path(base).resolve(),Path(package).resolve()
    train_first(base,python,package)
    outer=read(package/'manifest.json');_,boundary=create(package,outer)
    prepare_child(boundary)
    command(base,'FIRST_EXPORT',[python,'-B','-m','research.b1_formal30_20261024.first_export',
        '--base',base,'--root',package,'--destination',base/'first_inference'],boundary,cwd=package)
    prepare_child(boundary)
    binding=bind_student(base,package/'evidence/ORIGINAL_SCIENTIFIC_SCOPE.json',package/'evidence/NATIVE_TEMPLATE.json')
    config=read(base/'JOB_CONFIG.json');ref=config['offline_input'];archive=base/'OFFLINE_INPUT.tar'
    if (ref['bytes'],ref['sha256'])!=(9082880,'869cde983f5905631888dc233b29861ddc976d6fcad87f453751a78b3788ae50'):
        raise ValueError('Original fixed offline teacher archive required')
    objects=boundary.controlled.objects
    with complete_unit(boundary):proof=objects.get(ref,archive,ref['bytes'])
    if sha(archive)!=ref['sha256']:raise ValueError('Actual offline archive differs')
    atomic(base/'OFFLINE_INPUT_BYTE_RESTORE.json',proof)
    unpack(archive,base/'offline_inputs',16*1024**2)
    verify_offline(base/'offline_inputs',base/'offline_inputs/OFFLINE_TEACHER_PREFIX_CONTRACT.json')
    reserve_tuple(base,binding,boundary)
    os.environ.update(MUJOCO_GL='osmesa',PYOPENGL_PLATFORM='osmesa',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    prepare_child(boundary)
    try:
        command(base,'STUDENT_NATIVE',[python,'-B','-m','research.b1_formal30_20261024.native_worker','--base',base],boundary,cwd=package)
    except RuntimeError:
        # Closed abrupt exits still need their partial trace/log archive.
        # A timeout/unresolved child cannot satisfy this closure check.
        closed_child(base/'cold_children/STUDENT_NATIVE')
    return publish(base,boundary)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--base',required=True);parser.add_argument('--package',required=True)
    args=parser.parse_args();run(args.base,sys.executable,args.package)
