"""Audit original provider source, operation journals and raw complete capsules."""
import io
import math
from pathlib import Path
import tarfile
from research.pusht_formal_act_20261024.portable_unit.manifest import read, atomic
from research.pusht_formal_act_20261024.portable_unit.state import fingerprint
from research.b1_exposure_screen_20261025.readback import read_archive
from .gpu_qualification import SCOPE,FIELDS
from .submit_qualification import NOTEBOOK_SHA,SLUG

ROOT=Path(__file__).resolve().parents[2]


def audit(download, provider, terminal):
    if (provider.get('kernel_id'),provider.get('version'),provider.get('ref'),
        provider.get('notebook_sha256'),provider.get('source_verified'))!=(140710099,1,SLUG,NOTEBOOK_SHA,True):
        raise ValueError('Original dispatched source not verified')
    if terminal.get('kernel_id')!=140710099 or terminal.get('version')!=1 or terminal.get('provider',{}).get('status')!='COMPLETE':
        raise ValueError('Original provider terminal COMPLETE required')
    import torch
    evidence={}
    for phase,calls in [('continuous',2),('restored',1)]:
        archives=list(Path(download).rglob(phase+'.tar'))
        receipts=list(Path(download).rglob(phase+'_ARCHIVE.json'))
        if len(archives)!=1 or len(receipts)!=1:raise ValueError('Ambiguous/missing phase archive')
        inventory,docs=read_archive(archives[0],read(receipts[0]))
        supervisor=docs['SUPERVISOR_INTENT.json'];exit=docs['CHILD_EXIT.json']
        if (supervisor['seconds'],supervisor['shutdown_grace'],supervisor['automatic_replay'])!=(240,30,False):
            raise ValueError('Supervisor scope differs')
        if exit['returncode']!=0 or exit['timed_out'] or exit['forced_kill']:raise ValueError('Unclean phase exit')
        end=docs['result/TERMINAL.json']
        if (end['scope'],end['phase'],end['status'],end['construction_attempts'],end['update_attempts'],end['update_returns'],end['formal_updates'],end['native_calls'])!=(SCOPE,phase,'PHASE_COMPLETE',1,calls,calls,0,0):
            raise ValueError('Phase accounting differs')
        if end['owner']['pid']!=docs['CHILD_STARTED.json']['pid']:raise ValueError('Supervisor/worker identity differs')
        for n in range(1,calls+1):
            start=docs[f'result/UPDATE_{n}_STARTED.json'];metrics=docs[f'result/UPDATE_{n}_RESULT.json']
            if (start['update_attempts'],start['update_returns'])!=(n,n-1):raise ValueError('Operation journal differs')
            if set(metrics)!={'loss','gradient_norm','elapsed_s','sampled_windows'} or metrics['sampled_windows']!=4:
                raise ValueError('Update metric scope differs')
            if not all(type(v) in (int,float) and math.isfinite(v) for v in metrics.values()):
                raise ValueError('Nonfinite update metric')
        with tarfile.open(archives[0]) as t:
            value=torch.load(io.BytesIO(t.extractfile('result/step2.pt').read()),map_location='cpu',weights_only=False)
            fp={k:fingerprint(value[k]) for k in FIELDS}
            if value['step']!=2 or value['sampled_windows']!=8:raise ValueError('Wrong endpoint')
            if phase=='continuous':
                split=torch.load(io.BytesIO(t.extractfile('result/split.pt').read()),map_location='cpu',weights_only=False)
                if split['step']!=1 or split['sampled_windows']!=4:raise ValueError('Wrong split')
        evidence[phase]=dict(inventory=inventory,docs=docs,fingerprints=fp)
    first=evidence['continuous'];second=evidence['restored']
    a=first['docs']['result/STAGE1.json'];b=second['docs']['result/QUALIFICATION.json']
    if (a['fingerprints']!=first['fingerprints'] or b['fingerprints']!=second['fingerprints']
            or first['fingerprints']!=second['fingerprints'] or a['owner']==b['restored_process']
            or b['first_process']!=a['owner'] or b['stage1_sha256']!=first['inventory']['result/STAGE1.json']
            or a['split']['sha256']!=first['inventory']['result/split.pt']):
        raise ValueError('Original split/full-state continuation chain differs')
    metrics1=first['docs']['result/UPDATE_2_RESULT.json'];metrics2=second['docs']['result/UPDATE_1_RESULT.json']
    if {k:v for k,v in metrics1.items() if k!='elapsed_s'}!={k:v for k,v in metrics2.items() if k!='elapsed_s'}:
        raise ValueError('Replayed update metrics differ')
    return dict(status='GPU_CROSS_PROCESS_EVIDENCE_ACCEPTED_NOT_FORMAL_OR_PROVIDER_ADMISSION',
        provider_identity=provider,policy_constructions=2,optimizer_calls=3,
        formal_optimizer_updates=0,native_calls=0,raw_capsule_fingerprints=first['fingerprints'],
        provider_persistence_verified=False,cross_kernel_verified=False)


if __name__=='__main__':
    report=ROOT/'reports/b1_remaining_kaggle_20261025'
    result=audit(report/'qualification_output001',read(report/'QUALIFICATION_SOURCE_READBACK_001.json'),
                 read(report/'QUALIFICATION_TERMINAL_STATUS_001.json'))
    atomic(report/'QUALIFICATION_ACCEPTANCE_001.json',result);print(result['status'])
