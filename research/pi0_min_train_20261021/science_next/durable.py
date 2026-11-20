"""Append-only evaluation transactions; imports never allocate or execute native work."""
import hashlib
import json
import os
from pathlib import Path
import time
from .native import episode, PartialEpisode


def plain(value):
    if isinstance(value,dict):return {k:plain(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [plain(v) for v in value]
    if hasattr(value,'tolist'):return plain(value.tolist())
    if isinstance(value,float) and not __import__('math').isfinite(value):
        return {'nonfinite':repr(value)}
    return value


def write(path, value, replace=False):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    payload=(json.dumps(plain(value),allow_nan=False,indent=2)+'\n').encode()
    if not replace:
        with path.open('xb') as f:f.write(payload);f.flush();os.fsync(f.fileno())
    else:
        temp=path.with_name(path.name+'.pending')
        with temp.open('wb') as f:f.write(payload);f.flush();os.fsync(f.fileno())
        os.replace(temp,path)


class Ledger:
    """Reserve before native write; incomplete reservations remain UNKNOWN.

    Physics confirmations are kept in memory within each50-step control and
    committed durably at its boundary. A crash retains the reservation, not a
    false claim that all reserved calls completed.
    """
    def __init__(self, path, caps, deadline):
        self.path=Path(path)
        if self.path.exists():raise FileExistsError('Existing ledger: explicit recovery, never reset counters')
        self.caps=dict(caps);self.used=dict.fromkeys(caps,0);self.confirmed=dict(live_controls=0,live_physics=0)
        self.completed_physics=dict(live=0,trial=0,replay=0)
        self.pending=None;self.trial_pending=None;self.deadline=deadline
        self.persist()
    def tick(self):
        if time.time()>=self.deadline:raise TimeoutError('Bound caller deadline')
    def persist(self):
        write(self.path,dict(charged=self.used,confirmed=self.confirmed,pending=self.pending,
                            completed_physics=self.completed_physics,deadline=self.deadline),replace=True)
    def charge(self,key,count=1):
        self.tick()
        if type(count) is not int or count<0 or key not in self.caps or self.used[key]+count>self.caps[key]:
            raise ValueError('Unregistered/excess native charge: '+key)
        self.used[key]+=count;self.persist()
    def reserve(self,**counts):
        self.tick()
        if self.pending is not None or counts!={'live_controls':1,'live_physics':50}:
            raise ValueError('Unfinished or invalid control transaction')
        if any(self.used[k]+n>self.caps[k] for k,n in counts.items()):raise ValueError('Control cap')
        self.pending=dict(reserved=counts,confirmed=dict.fromkeys(counts,0))
        for k,n in counts.items():self.used[k]+=n
        self.persist()
    def confirm_call(self,key,count=1):
        self.tick()
        if self.pending is None or key not in self.pending['reserved'] or type(count) is not int or count<0:
            raise ValueError('No valid reservation')
        if self.pending['confirmed'][key]+count>self.pending['reserved'][key]:raise ValueError('Excess confirmation')
        self.pending['confirmed'][key]+=count
    def commit(self):
        if self.pending is None or self.pending['reserved']!=self.pending['confirmed']:
            raise ValueError('Incomplete native transaction')
        for k,n in self.pending['confirmed'].items():self.confirmed[k]+=n
        self.pending=None;self.persist()


def run_unit(output, identity, world, server, **kwargs):
    """Existing output always refuses replay, including UNKNOWN and valid failure."""
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    write(output/'OPENED.json',dict(identity=identity,epoch=time.time(),no_replay=True))
    def event(name,values):
        with (output/'EVENTS.jsonl').open('a',encoding='utf8') as f:
            f.write(json.dumps(plain(dict(event=name,values=values)),allow_nan=False)+'\n')
            f.flush();os.fsync(f.fileno())
    before=dict(world.ledger.used)
    try:
        result=episode(world,server,on_event=event,**kwargs)
        if kwargs.get('qualification') and (result['status']!='QUALIFICATION_PREFIX_COMPLETE'
                or result['controls_completed']!=6 or result['queries']!=1):
            result.update(status='QUALIFICATION_FAILED',reason=result.get('reason','INCOMPLETE_PREFIX'))
    except PartialEpisode as error:
        result=error.result
    except BaseException as error:
        result=dict(status='UNKNOWN',error_type=type(error).__name__,
                    reason='Caller or pre-episode failure; inspect event journal and ledger')
    finally:
        world.ledger.persist()
    result['identity']=identity
    result['charged_delta']={k:world.ledger.used[k]-before[k] for k in before}
    result['pending_native_transaction']=world.ledger.pending
    write(output/'RESULT.json',result)
    write(output/'CLOSED.json',dict(status=result['status'],result_sha256=hashlib.sha256(
        (output/'RESULT.json').read_bytes()).hexdigest(),epoch=time.time(),
        meaning='Unit durably closed, not provider commit or VM release'))
    return result


def observation_qualification(package, output, contract, deadline):
    """Run unchanged49-control gate once. It closes its own World on return."""
    from research.pusht_observation_m2_20261021.gate import run
    status=run(package,output,contract,deadline)
    if status!='PASS_PRODUCTION_OBSERVATION_REPLAY_NOT_DATASET_ADMISSION':
        raise RuntimeError('Observation qualification did not pass; no prefix or science')
    return status


def qualify_prefix(output, identity, world, server, *, root, inference_seed, bounds):
    result=run_unit(output,identity,world,server,root=root,delta=[0.,0.],
                    inference_seed=inference_seed,bounds=bounds,max_controls=6,qualification=True)
    if result['status']!='QUALIFICATION_PREFIX_COMPLETE':
        raise RuntimeError('Incomplete six-control prefix; no Base evaluation or training')
    return result


def integrated_qualification(package, output, observation_contract, backend_binding,
                             identity, deadline, server_factory):
    """Compose the unchanged fixture gate and new prefix, once in this process.

    The fixture gate tears down its World, so the prefix explicitly constructs
    a second World. server_factory must return the exact official-Base server;
    model acquisition/admission and later training stay with the owner caller.
    """
    import sys
    from .native import construct_world
    policy=backend_binding['action_policy']
    if policy['status']!='R0_ACCEPTED_EXPERT_ENVELOPE_DEVELOPMENT_ONLY':
        raise ValueError('Action policy is not bound to accepted scope')
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    write(output/'OPENED.json',dict(identity=identity,epoch=time.time()))
    world=ledger=None
    sys.path.insert(0,str(Path(package).resolve()))
    try:
        observation_qualification(package,output/'observation49',observation_contract,deadline)
        # This ledger belongs to prefix plus both scientific endpoints. The
        # separate unchanged49-control gate maintains its own immutable ledger.
        caps=dict(model_constructors=1,data_constructors=2,renderer_constructors=1,
                  evaluation_resets=25,forward_calls=25,renders=48062,
                  live_controls=24006,live_physics=1200300)
        ledger=Ledger(output/'EVALUATION_LEDGER.json',caps,deadline)
        world=construct_world(package,backend_binding,ledger)
        write(output/'MODEL_CONSTRUCTION_ENTERED.json',dict(epoch=time.time()))
        server=server_factory()
        cfg=server.policy.config
        if (cfg.chunk_size,cfg.n_action_steps,cfg.num_inference_steps)!=(16,6,10):
            raise ValueError('pi0 serving configuration differs')
        write(output/'MODEL_CONSTRUCTION_RETURNED.json',dict(epoch=time.time()))
        result=qualify_prefix(output/'prefix6',identity,world,server,root=2036305999,
                              inference_seed=2036305999+1000000+7101,
                              bounds=(policy['low'],policy['high']))
        # Caller retains these same objects for Base12, avoiding a hidden third
        # World/model construction. Formal episode() resets queues and RNG.
        write(output/'RESULT.json',dict(status='QUALIFICATION_COMPLETE_NOT_SCIENCE',
              observation49='PASS',prefix6=result['status'],identity=identity))
        return world,server,ledger
    except BaseException as error:
        if world is not None:
            try:world.close()
            except BaseException as close_error:
                write(output/'TEARDOWN_ERROR.json',dict(error_type=type(close_error).__name__))
        if ledger is not None:ledger.persist()
        write(output/'FAILED.json',dict(status='QUALIFICATION_FAILED_NO_SCIENCE',
              error_type=type(error).__name__,identity=identity))
        raise
    finally:
        sys.path.pop(0)
