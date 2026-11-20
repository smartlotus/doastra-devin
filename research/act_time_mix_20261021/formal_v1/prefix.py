"""One same-runtime fixture replay plus unexecuted MX current/anchor queries."""
import copy
import importlib.util
from pathlib import Path
import sys
import time
import numpy as np
from research.pusht_act_pool_20261021.portable_unit.manifest import read,sha,digest,atomic
from .inputs import ready,asset
from .native import Ledger,finite_state,query,WORLD_SHA
from . import legal

PREFIX_CAPS=dict(model_constructors=1,data_constructors=2,renderer_constructors=1,
                 scientific_reset=1,forward_calls=1,renders=6,live_controls=49,live_physics=2450,neural_calls=2)
MODEL_CAPS=dict(constructors=1,strict_loads=1,anchor_copies=1,current_queries=1,anchor_forwards=1)


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module);return module


def run(root,contract,directory,publish,storage):
    c=read(contract);_,manifest,_=ready(root,c)
    p=c['prefix']
    if p['fixture_root']!=2036102999 or p['caps']!=PREFIX_CAPS or p['model_call_caps']!=MODEL_CAPS or p['current_queries']!=1 or p['anchor_forwards']!=1 or p['optimizer_updates']!=0:
        raise ValueError('Exact same-runtime prefix required')
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
    atomic(directory/'OPENED.json',dict(contract_sha256=sha(contract),fixture_root=2036102999,formal_updates=0,development_episodes=0))
    # All helpers/assets are explicitly sealed; no legacy launch policy is used.
    gate=load(asset(root,p['observation_gate']),'mx_observation_gate')
    m1=load(asset(root,p['fixture_reader']),'mx_fixture_reader')
    m1.verify_platform_environment()
    rules=load(asset(root,p['rules']),'mx_fixture_rules')
    world_module=load(asset(root,c['world']),'mx_prefix_world')
    if sha(asset(root,c['world']))!=WORLD_SHA:raise ValueError('World source differs')
    initial,trace,frames=m1.load_fixture(asset(root,p['fixture']),p['fixture']['sha256'])
    class PrefixLedger(Ledger):
        def charge(self,key,count=1):
            super().charge('scientific_reset' if key=='technical_reset' else key,count)
        def commit(self,counts=None):
            super().commit(dict(live_controls=1,live_physics=50) if counts is None else counts)
    ledger=PrefixLedger(directory/'native_ledger',digest(c),storage,limits_override=PREFIX_CAPS)
    ledger.api=dict.fromkeys(gate.API_CAPS,0)
    world=None;error=None;status='PREFIX_FAILED_FORMAL_NOT_RUN';extra={};predictions={}
    model_calls=dict(constructors=0,strict_loads=0,anchor_copies=0,current_queries=0,anchor_forwards=0)
    def model_event(key):
        if model_calls[key]>=MODEL_CAPS[key]:raise ValueError('Prefix neural call cap exhausted: '+key)
        model_calls[key]+=1;atomic(directory/'MODEL_CALLS.json',model_calls,replace=True)
    try:
        import torch
        import mujoco
        old_environment=read(asset(root,p['native_environment']))
        if sha(Path(mujoco.__file__).parent/'libmujoco.so.3.3.7')!=old_environment['mujoco_library_sha256']:
            raise ValueError('Original native library differs')
        from research.pusht_act_pool_20261021.portable_unit import vendor_act,state
        from research.act_time_mix_20261021 import core
        with gate.LimitedCalls(mujoco,ledger):
            world=world_module.World(dict(scene=str(asset(root,c['scene']))),ledger)
            comparisons=gate.replay_observations(world,initial,trace,frames,rules.replay_errors)
            finite_state(world.record(world.live))
            atomic(directory/'WORLD_REPLAY.json',dict(comparisons=comparisons,charged=ledger.used,public_api=ledger.api))
        if ledger.used['live_controls']!=49 or ledger.confirmed['live_physics']!=2450 or ledger.used['renders']!=6 or ledger.used['forward_calls']!=1:
            raise ValueError('Prefix replay call counts differ')
        source=c['initial_model'];model_event('constructors')
        policy=vendor_act.make_model(7101,asset(root,source['config']),asset(root,source['backbone']))
        saved=torch.load(asset(root,source['checkpoint']),map_location='cpu',weights_only=False)
        if saved['step']!=5000 or saved['identity']!=source['checkpoint_identity']:raise ValueError('Prefix initial checkpoint differs')
        policy.load_state_dict(saved['model'],strict=True);model_event('strict_loads')
        theta0=state.fingerprint(saved['model']);del saved
        if theta0!=read(asset(root,source['manifest']))['tensor_fingerprint']:raise ValueError('Prefix initial tensor fingerprint differs')
        core.configure(policy);anchor=copy.deepcopy(policy);core.configure(anchor,anchor=True);model_event('anchor_copies')
        anchor_before=state.fingerprint(anchor.state_dict())
        # Inputs already observed at fixture frames1/0; never render/query future expert observations.
        from research.pusht_act_pool_20261021.portable_unit.vendor_data import observation_numpy
        from research.act_time_mix_20261021.driver import batch_hash
        current=frames[1];past=frames[0]
        ledger.charge('neural_calls');model_event('current_queries')
        normalized,physical,input_proof=query(policy,manifest['stats'],current['pixels'],current['state']['joint_state'],'cuda')
        predictions.update(current_H16=normalized,physical_H6=physical)
        if normalized.shape!=(16,2) or not np.isfinite(normalized).all():raise ValueError('Prefix full H16 invalid')
        candidates=legal.Candidates();candidates.inspect(physical)
        obs=observation_numpy(past['pixels'],past['state']['joint_state'],manifest['stats'])
        y={k:torch.from_numpy(v[None]).cuda() for k,v in obs.items()}
        ledger.charge('neural_calls');model_event('anchor_forwards')
        with torch.no_grad():q=core.zero_latent_forward(anchor,y)
        predictions['anchor_H16']=q.detach().cpu().numpy()
        if not torch.isfinite(q).all() or state.fingerprint(anchor.state_dict())!=anchor_before:
            raise ValueError('Prefix immutable anchor differs')
        if ledger.pending is not None or any(ledger.used.get(k)!=v for k,v in PREFIX_CAPS.items()) or model_calls!=MODEL_CAPS:raise ValueError('Prefix scope incomplete')
        extra=dict(theta0=theta0,current_input=input_proof,past_observation_sha256=batch_hash(obs),
                   current_frame=1,past_frame=0,anchor_unchanged=True,neural_actions_executed=0)
        status='MX_SAME_RUNTIME_PREFIX_PASS'
    except BaseException as exc:error=type(exc).__name__
    finally:
        if predictions:
            with (directory/'PREDICTIONS.npz').open('xb') as out:np.savez_compressed(out,**predictions)
        if world is not None:
            try:world.close()
            except BaseException as exc:status='PREFIX_FAILED_FORMAL_NOT_RUN';error='Teardown:'+type(exc).__name__
        ledger.persist()
        result=dict(status=status,error_type=error,fixture_root=2036102999,native_charged=ledger.used,
                    native_confirmed=ledger.confirmed,public_api=ledger.api,model_calls=model_calls,
                    formal_optimizer_updates=0,development_episodes=0,extra=extra)
        atomic(directory/'RESULT.json',result)
        receipts={}
        for item in sorted(directory.rglob('*')):
            if item.is_file():receipts[item.relative_to(directory).as_posix()]=publish(item,'PREFIX-'+item.relative_to(directory).as_posix().replace('/','-'))
    if status!='MX_SAME_RUNTIME_PREFIX_PASS':raise RuntimeError('Same-runtime prefix failed; formal work remains NOT_RUN')
    return dict(result,provider_receipts=receipts)
