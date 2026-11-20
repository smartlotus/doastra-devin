"""Host-side semantic audit of exact, source-verified Kaggle unit outputs.

This verifier performs no provider calls or dispatch. The controller must obtain
the source/terminal evidence directly for its fixed submitted kernel/version.
"""
import io
import json
import math
import random
from pathlib import Path
import tarfile
from research.pusht_formal_act_20261024.portable_unit.manifest import digest, sha
from research.pusht_formal_act_20261024.portable_unit.state import fingerprint
from research.b1_exposure_screen_20261025.readback import read_archive
from research.b1_exposure_screen_20261025.staging import CONTRACT_ID
from .segment_schedule import ORDER,build


def finite(value):
    return type(value) in (int,float) and math.isfinite(value)


def validate_capsule(value, unit, identity, contract, reference, previous=None):
    """Reference is the independently accepted original ACT qualification capsule.

    Reconstruct the full original sampler stream, not just its reported counters.
    No policy construction, forward pass or CUDA initialization occurs here.
    """
    import numpy as np
    import torch
    step=unit['end_step']
    if (value['identity']!=identity or value['step']!=step or type(value['step']) is not int
            or value['sampled_windows']!=step*4 or value['precision']!='fp32'
            or value['scheduler'] is not None or value['scaler'] is not None
            or value['stats']!=contract['stats'] or value['recipe']!=reference['recipe']
            or value['platform']!=reference['platform']
            or not finite(value['elapsed']) or value['elapsed']<0):
        raise ValueError('Scientific capsule identity/recipe/cursor differs')
    model=value['model'];expected=reference['model']
    if set(model)!=set(expected):raise ValueError('Original ACT tensor names differ')
    for name,tensor in model.items():
        if (not isinstance(tensor,torch.Tensor) or tensor.shape!=expected[name].shape
                or tensor.dtype!=expected[name].dtype or not torch.isfinite(tensor).all()):
            raise ValueError('ACT tensor structure/finite state differs')
    optimizer=value['optimizer'];refopt=reference['optimizer']
    if fingerprint(optimizer['param_groups'])!=fingerprint(refopt['param_groups']):
        raise ValueError('Original AdamW parameter groups differ')
    if step==0:
        if optimizer['state']:raise ValueError('Fresh initial0 has optimizer history')
    else:
        if set(optimizer['state'])!=set(refopt['state']):raise ValueError('AdamW state missing')
        for key,state in optimizer['state'].items():
            if set(state)!=set(refopt['state'][key]):raise ValueError('AdamW fields differ')
            for name,tensor in state.items():
                target=refopt['state'][key][name]
                if (not isinstance(tensor,torch.Tensor) or tensor.shape!=target.shape
                        or tensor.dtype!=target.dtype or not torch.isfinite(tensor).all()):
                    raise ValueError('AdamW tensor structure/finite state differs')
            if state['step'].item()!=step:raise ValueError('AdamW step differs')
    ids=contract['data']['base30_ids' if unit['model']['dose']==30 else 'expanded_ids']
    rows={r['id']:r for r in contract['episodes']}
    rng=np.random.default_rng(unit['model']['seed']+1);trace=[];exposure=dict.fromkeys(ids,0)
    for n in range(1,step+1):
        samples=[]
        for e in rng.integers(len(ids),size=4):
            e=int(e);frame=int(rng.integers(rows[ids[e]]['frames']))
            samples.append(dict(episode_id=ids[e],episode_index=e,start_frame=frame,branch='uniform'))
            exposure[ids[e]]+=1
        trace.append(dict(update=n,samples=samples))
    sampler=dict(rng=rng.bit_generator.state,sample_trace=trace,exposure=exposure)
    if fingerprint(value['sampler'])!=fingerprint(sampler):
        raise ValueError('Original seeded sampling stream differs')
    if set(value['rng'])!={'python','numpy','torch','cuda'} or len(value['rng']['cuda'])!=1:
        raise ValueError('Complete single-device RNG state required')
    for key in ('torch','cuda'):
        tensors=[value['rng'][key]] if key=='torch' else value['rng'][key]
        targets=[reference['rng'][key]] if key=='torch' else reference['rng'][key]
        if any(not isinstance(t,torch.Tensor) or t.dtype!=torch.uint8 or t.shape!=target.shape
               for t,target in zip(tensors,targets)):
            raise ValueError('Invalid RNG tensor')
    random.Random().setstate(value['rng']['python'])
    np.random.RandomState().set_state(value['rng']['numpy'])
    torch.Generator(device='cpu').set_state(value['rng']['torch'])
    history=value['validation_history']
    if ([r.get('step') for r in history]!=unit['required_history_after']
            or any(set(r)!={'step','l1'} or not finite(r['l1']) for r in history)):
        raise ValueError('Complete original validation cadence required')
    if previous is not None:
        if (previous['identity']!=identity or previous['step']!=unit['start_step']
                or history[:-1]!=previous['validation_history'] or value['elapsed']<previous['elapsed']
                or value['sampler']['sample_trace'][:unit['start_step']]!=previous['sampler']['sample_trace']):
            raise ValueError('Prior history/cost/state chain differs')
    elif not unit['fresh_initialization']:
        raise ValueError('Training segment requires accepted prior capsule')
    return {key:fingerprint(value[key]) for key in value}


def validate_events(events,unit,history,seconds):
    names=['CONSTRUCTION_STARTED']
    for unused in range(unit['optimizer_updates']):names+=['UPDATE_STARTED','UPDATE_RETURNED']
    names+=['VALIDATION_STARTED','VALIDATION_RETURNED','LOCAL_CAPSULE_SAVED']
    if [r.get('event') for r in events]!=names:raise ValueError('Missing/repeated/in-flight operation')
    attempts=returns=0;step=unit['start_step'];elapsed=0.
    for row in events:
        kind=row['event']
        if kind=='UPDATE_STARTED':attempts+=1
        if kind=='UPDATE_RETURNED':
            returns+=1;step+=1;m=row['metrics']
            if (set(m)!={'loss','gradient_norm','elapsed_s','sampled_windows'}
                    or m['sampled_windows']!=4 or not all(finite(v) for v in m.values())):
                raise ValueError('Original finite update metrics required')
        if (row['unit_id']!=unit['id'] or row['step']!=step
                or (row['update_attempts'],row['update_returns'])!=(attempts,returns)
                or not finite(row['elapsed_s']) or not elapsed<=row['elapsed_s']<=seconds):
            raise ValueError('Operation counters/time sequence differ')
        elapsed=row['elapsed_s']
        if kind=='VALIDATION_RETURNED' and row['l1']!=history[-1]['l1']:
            raise ValueError('Validation result differs from capsule')


def audit(archive, receipt, *, contract, prefix, unit, revision, source,
          expected_provider, terminal, seconds, grace, reserve, reference,
          predecessor=None, previous=None):
    """Produces a scientific artifact receipt; campaign admission remains separate.

    predecessor contains the exact worker PREDECESSOR binding; previous is the
    host path to its already accepted full capsule. Neither can be inferred from
    arbitrary filenames or a latest-version URL.
    """
    if unit not in build(contract,prefix)['units']:raise ValueError('Unregistered unit')
    if (set(expected_provider)!={'kernel_id','version','ref','notebook_sha256'}
            or source.get('source_verified') is not True
            or any(source.get(k)!=v for k,v in expected_provider.items())
            or terminal['kernel_id']!=expected_provider['kernel_id']
            or terminal['version']!=expected_provider['version'] or terminal['provider']['status']!='COMPLETE'):
        raise ValueError('Original source-verified terminal provider identity required')
    inventory,docs=read_archive(archive,receipt)
    supervisor=docs['SUPERVISOR_INTENT.json'];ended=docs['CHILD_EXIT.json']
    if ((supervisor['seconds'],supervisor['shutdown_grace'],supervisor['automatic_replay'])!=(seconds,grace,False)
            or ended['returncode']!=0 or ended['timed_out'] or ended['forced_kill']):
        raise ValueError('Clean bounded owned-child exit required')
    identity=digest(dict(contract_id=CONTRACT_ID,model=unit['model'],runtime_revision_sha256=revision))
    begin=docs['result/INTENT.json'];end=docs['result/TERMINAL.json'];local=docs['result/LOCAL_CAPSULE.json']
    for row in (begin,end):
        if (row['unit']!=unit or row['identity']!=identity or row['runtime_revision_sha256']!=revision
                or row['seconds']!=seconds or row['save_reserve_seconds']!=reserve
                or row['provider_committed'] or row['successor_admitted']):
            raise ValueError('Worker unit/runtime evidence differs')
    if (not finite(end['elapsed_s']) or end['elapsed_s'] < 0
            or end['elapsed_s'] > seconds):
        raise ValueError('Terminal elapsed time exceeds bounded unit budget')
    keys=('construction_attempts','update_attempts','update_returns','validation_attempts','validation_returns')
    if (tuple(begin[k] for k in keys)!=(0,0,0,0,0)
            or tuple(end[k] for k in keys)!=(1,unit['optimizer_updates'],unit['optimizer_updates'],1,1)
            or end['step']!=unit['end_step'] or end['stop_requested'] or end['pause_reason'] is not None
            or end['status']!='UNIT_LOCAL_COMPLETE_PENDING_PROVIDER'
            or local['status']!=end['status'] or local['identity']!=identity
            or local['unit_id']!=unit['id'] or local['provider_committed'] or local['successor_admitted']):
        raise ValueError('Paused/partial/unexpected result cannot advance')
    if unit['fresh_initialization']:
        if predecessor is not None or previous is not None or 'result/PREDECESSOR.json' in docs:
            raise ValueError('Fresh model must not warmstart')
    elif (predecessor is None or docs['result/PREDECESSOR.json']!=predecessor
          or predecessor['unit_id']!=unit['restore_from']):
        raise ValueError('Exact accepted provider predecessor required')
    import torch
    previous_value=None
    if previous is not None:
        if sha(previous)!=predecessor['capsule_sha256']:
            raise ValueError('Actual local predecessor bytes differ')
        previous_value=torch.load(previous,map_location='cpu',weights_only=False)
    with tarfile.open(archive) as stream:
        member=stream.getmember('result/state.pt')
        value=torch.load(io.BytesIO(stream.extractfile(member).read()),map_location='cpu',weights_only=False)
        events=[json.loads(line) for line in stream.extractfile('result/EVENTS.jsonl') if line.strip()]
    if (end['capsule']!={k:local[k] for k in ('step','sha256','bytes')}
            or local['sha256']!=inventory['result/state.pt'] or local['bytes']!=member.size
            or local['step']!=value['step'] or end['validation_history']!=value['validation_history']
            or docs['result/RUNTIME.json']!=value['platform']):
        raise ValueError('Raw capsule differs from local journals')
    if (not finite(local.get('elapsed', 0.0)) or local.get('elapsed', 0.0) < 0
            or local.get('elapsed', 0.0) > seconds
            or end['elapsed_s'] < local.get('elapsed', 0.0)
            or end['elapsed_s'] < events[-1]['elapsed_s']):
        raise ValueError('Capsule/terminal elapsed time sequence differs')
    hashes=validate_capsule(value,unit,identity,contract,reference,previous_value)
    validate_events(events,unit,value['validation_history'],seconds)
    if events[-1]['capsule_sha256']!=local['sha256']:raise ValueError('Last saved capsule differs')
    return dict(status='KAGGLE_SEGMENT_FULL_STATE_ACCEPTED_NOT_CAMPAIGN_ADMISSION',
        tier='KAGGLE_VERSIONED_OUTPUT_FULL_BYTE_HOST_READBACK',provider=expected_provider,
        archive_sha256=sha(archive),archive_bytes=Path(archive).stat().st_size,
        capsule_sha256=local['sha256'],capsule_bytes=member.size,unit=unit,
        identity=identity,runtime_revision_sha256=revision,raw_field_fingerprints=hashes,
        optimizer_updates=unit['optimizer_updates'],cumulative_model_step=value['step'],
        predecessor=predecessor,provider_artifact_verified=True,
        drive_persistence_verified=False,successor_admitted=False)
