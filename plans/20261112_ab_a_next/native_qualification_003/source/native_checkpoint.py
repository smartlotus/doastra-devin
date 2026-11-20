"""Complete A2 checkpoint preparation using the caller's existing codec/budget.

No native imports or execution at import time. Restore is a single state restore,
not a resume loop or a native qualification claim. A single caller owns the run.
"""
import copy
from dataclasses import asdict, dataclass, is_dataclass
import hashlib
import json
import os
from pathlib import Path
import re

import numpy as np


CODEC_SOURCE_SHA256='5a58830010b41de6f5e3964855e73cb4e7e22d9535a6a1de64f5832cababd93d'
CHECKPOINT_SCHEMA='ab-a-next-native-checkpoint-v2'
HASH_NAMESPACES={'input_sha256':'AB_B_SO100_HISTORY_V1','observation_sha256':'AB_A_OBSERVATION_WINDOW_V1'}


def require(condition,message):
    if not condition:raise ValueError(message)


def file_sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def array_sha(value):
    value=np.asarray(value)
    return identity(dict(dtype=str(value.dtype),shape=list(value.shape),bytes_sha256=hashlib.sha256(value.tobytes(order='C')).hexdigest()))


def plain(value):
    return asdict(value) if is_dataclass(value) else copy.deepcopy(value)


def counts_valid(value):
    require(type(value)is dict and all(isinstance(k,str) and type(v)is int and v>=0 for k,v in value.items()),'Invalid cumulative budget counts')


def exclusive_json(path,value):
    """Publish last via same-directory hard link; never replace an old receipt."""
    temporary=path.with_suffix('.pending')
    body=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
    with temporary.open('xb') as stream:
        stream.write(body);stream.flush();os.fsync(stream.fileno())
    os.link(temporary,path)  # atomic exclusive creation, unlike os.replace
    temporary.unlink()
    return hashlib.sha256(body).hexdigest()


def make_checkpoint(directory,*,max_bytes):
    """Return a Context.checkpoint callback for one new unique directory."""
    require(type(max_bytes)is int and max_bytes>0,'Explicit checkpoint byte cap required')
    directory=Path(directory)
    def checkpoint(*,run_id,binding,cut_identity,current,active_plan,policy_rng,ambient_rng_getter,
                   budget_counts,committed_controls,schedule_digest,env,mj,codec,source_saved_cut,
                   next_absolute_control,next_query_control):
        cut=plain(cut_identity);plan=plain(active_plan);counts=copy.deepcopy(budget_counts)
        counts_valid(counts)
        control=current.current.control;origin=cut['slot']['control']
        require(type(committed_controls)is int and committed_controls>=0 and control==origin+committed_controls
                and control==next_absolute_control and 0<control<1000,'Checkpoint cursor differs')
        require(len(plan['actions'])==6 and plan['available_at']==plan['queried_at'] and
                plan['source_id']==cut['slot']['source_id'],'Active plan identity differs')
        offset=control-plan['queried_at']
        require(0<=offset<=6 and next_query_control==plan['queried_at']+6,'Checkpoint absolute query clock differs')
        require(plan['queried_at']>=origin and (plan['queried_at']-origin)%6==0,'Checkpoint continuation boundary differs')
        require(isinstance(schedule_digest,str) and re.fullmatch('[a-f0-9]{64}',schedule_digest),'Schedule identity required')
        source=Path(source_saved_cut)
        require(file_sha(source)==cut['native_sha256'],'Original source cut hash differs')
        history=[current.previous.model_observation(),current.current.model_observation()]
        pending=np.asarray(plan['actions'][offset:],dtype=np.float32).reshape((-1,2))
        rng=copy.deepcopy(dict(ambient=ambient_rng_getter(),policy=policy_rng.bit_generator.state))
        directory.mkdir(parents=False,exist_ok=False)
        packet=codec.capture(env,mj,history,pending,binding=binding,query_rng=rng,counters=counts)
        metadata=json.loads(packet['metadata'].item())
        require(metadata['binding']==binding and metadata['step']==control and metadata['counters']==counts
                and identity(metadata['query_rng'])==identity(rng),'Captured checkpoint metadata differs')
        require(np.array_equal(packet['pending'],pending),'Captured pending actions differ')
        checkpoint_path=directory/'NATIVE_STATE.npz'
        digest=codec.save(checkpoint_path,packet,max_bytes=max_bytes)
        require(file_sha(checkpoint_path)==digest,'Codec save byte proof differs')
        proof=dict(schema=CHECKPOINT_SCHEMA,status='COMPLETE_CHECKPOINT_CALLBACK',
            run_id=run_id,binding=binding,cut_identity=cut,source_saved_cut_sha256=cut['native_sha256'],
            checkpoint=dict(name=checkpoint_path.name,bytes=checkpoint_path.stat().st_size,sha256=digest),
            active_plan=plan,plan_offset=offset,pending_sha256=array_sha(pending),integration_sha256=array_sha(packet['integration']),
            query_rng_sha256=identity(rng),input_sha256=metadata['input_sha256'],
            observation_sha256=current.observation_sha256,hash_namespaces=HASH_NAMESPACES,budget_counts=counts,
            committed_controls=committed_controls,next_absolute_control=control,next_query_control=next_query_control,
            schedule_digest=schedule_digest,codec_source_sha256=CODEC_SOURCE_SHA256,automatic_replay=False,
            native_resume_loop_implemented=False)
        # A failed codec/capture/save cannot publish COMPLETE.json.
        receipt_path=directory/'COMPLETE.json'
        receipt_sha=exclusive_json(receipt_path,proof)
        return dict(path=str(receipt_path),bytes=receipt_path.stat().st_size,sha256=receipt_sha,
                    status=proof['status'],automatic_replay=False,native_qualified=False)
    return checkpoint


@dataclass(frozen=True)
class ResumeState:
    current: object
    active_plan: object
    policy_rng: object
    committed_controls: int
    next_absolute_control: int
    next_query_control: int
    schedule_digest: str
    cumulative_counts: dict


def restore(receipt,*,spec,expected_cut_identity,expected_schedule_digest,source_saved_cut,
            budget,env,mj,codec,native):
    """Validate then restore once; caller restores the existing PairBudget first.

    Only restores/renders may already exceed checkpoint counts. Other drift is
    rejected to prevent restoring an old physical state over later committed work.
    Existing budget reserves/commits the restore; no counter rollback is allowed.
    """
    receipt_path=Path(receipt['path'])
    require(receipt_path.stat().st_size==receipt['bytes'] and file_sha(receipt_path)==receipt['sha256'], 'Checkpoint receipt hash differs')
    proof=json.loads(receipt_path.read_bytes());cut=plain(expected_cut_identity)
    require(proof['schema']==CHECKPOINT_SCHEMA and proof['hash_namespaces']==HASH_NAMESPACES and proof['status']=='COMPLETE_CHECKPOINT_CALLBACK'
            and proof['automatic_replay'] is False and proof['codec_source_sha256']==CODEC_SOURCE_SHA256,'Checkpoint receipt schema differs')
    require(proof['run_id']==spec['run_id'] and proof['binding']==spec['binding'] and proof['cut_identity']==cut
            and proof['schedule_digest']==expected_schedule_digest,'Checkpoint run/binding/cut/schedule differs')
    require(file_sha(source_saved_cut)==proof['source_saved_cut_sha256']==cut['native_sha256'],'Source saved cut hash differs')
    require(proof['checkpoint']['name']=='NATIVE_STATE.npz','Unexpected checkpoint member path')
    path=receipt_path.parent/proof['checkpoint']['name']
    require(path.stat().st_size==proof['checkpoint']['bytes'] and file_sha(path)==proof['checkpoint']['sha256'],'Native checkpoint hash differs')
    saved=proof['budget_counts'];counts_valid(saved);counts_valid(dict(budget.counts))
    require(set(saved)==set(budget.counts),'Budget counter keys differ')
    for key,value in saved.items():
        require(budget.counts[key]>=value if key in {'restores','renders'} else budget.counts[key]==value,
                'Cumulative budget drift or rollback: '+key)
    plan=native.PlanSpec(**proof['active_plan']);control=proof['next_absolute_control'];offset=control-plan.queried_at
    require(type(proof['committed_controls'])is int and proof['committed_controls']>=0
            and type(proof['plan_offset'])is int and type(proof['next_query_control'])is int
            and len(plan.actions)==6 and plan.source_id==cut['slot']['source_id'] and plan.available_at==plan.queried_at
            and 0<=offset<=6 and offset==proof['plan_offset'] and proof['next_query_control']==plan.queried_at+6
            and type(control)is int and 0<control<1000 and control==cut['slot']['control']+proof['committed_controls']
            and plan.queried_at>=cut['slot']['control'] and (plan.queried_at-cut['slot']['control'])%6==0,
            'Checkpoint plan/cursor/absolute clock differs')
    packet=codec.load(path,proof['checkpoint']['sha256'])
    metadata=json.loads(packet['metadata'].item())
    require(metadata['binding']==spec['binding'] and metadata['step']==control and metadata['counters']==saved
            and metadata['input_sha256']==proof['input_sha256'] and identity(metadata['query_rng'])==proof['query_rng_sha256']
            and array_sha(packet['integration'])==proof['integration_sha256'],'Native checkpoint internal identity differs')
    pending=np.asarray(plan.actions[offset:],dtype=np.float32).reshape((-1,2))
    require(array_sha(packet['pending'])==proof['pending_sha256']==array_sha(pending),'Pending action queue differs')
    budget.guard()
    budget.reserve('a2:restore:'+proof['schedule_digest']+':'+str(control),restores=1,renders=1)
    history,restored_pending,restored_metadata=codec.restore(env,mj,packet,binding=spec['binding'])
    require(identity(restored_metadata)==identity(metadata) and np.array_equal(restored_pending,pending),'Codec restored metadata/queue differs')
    require(array_sha(codec.integration(env,mj))==proof['integration_sha256'],'Restored integration fingerprint differs')
    native.restore_rng(metadata['query_rng']['ambient'])
    rng=np.random.default_rng();rng.bit_generator.state=copy.deepcopy(metadata['query_rng']['policy'])
    current=native.window(history,control)
    require(current.current.control==control and current.observation_sha256==proof['observation_sha256'],'Restored observation history identity differs')
    budget.completed()
    return ResumeState(current,plan,rng,proof['committed_controls'],control,proof['next_query_control'],
                       proof['schedule_digest'],dict(budget.counts))
