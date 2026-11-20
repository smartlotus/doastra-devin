"""Formal H16/query6 evaluation on the frozen cloud World, without extra forward."""
import importlib.util
from pathlib import Path
import numpy as np
from research.pusht_act_pool_20261021.portable_unit.manifest import atomic, read, sha, digest
from research.pusht_act_pool_20261021.portable_unit.vendor_data import observation_numpy
from .evaluation import units, open_unit, record, analyze
from .inputs import ready, asset, NATIVE_CAPS
from .legal import METRIC, Candidates, FiniteBoundsRefusal
from research.act_time_mix_20261021.driver import batch_hash
from .vendor_support import NativeBudget, caps
import time

WORLD_SHA='3b99763c42cf0352d1d27f7db49b5d68e7bf050974a2488581f10e7ae390107e'


class Ledger(NativeBudget):
    """Existing World transaction ledger with cumulative formal-scope limits."""
    def __init__(self,run,identity,storage,*,limits_override=None):
        self.storage=storage;run=Path(run)
        limits=dict.fromkeys(caps(),0)
        limits.update(NATIVE_CAPS if limits_override is None else limits_override)
        if run.exists():
            if read(run/'IDENTITY.json')!=dict(identity=identity,caps=limits):raise ValueError('Native ledger identity changed')
            old=read(run/'NATIVE_BUDGET.json')
            if old['pending'] is not None:raise ValueError('PENDING_NATIVE_UNKNOWN: no replay')
            self.run=run;self.c={};self.limits=limits;self.used=old['charged'];self.confirmed=old['confirmed']
            self.completed_physics=old['completed_physics'];self.pending=None;self.trial_pending=None
            self.sequence=old['transactions'];self.packet_bytes=old['packet_bytes'];self.unit_trial=0
            self.started=time.monotonic()-old['elapsed_s'];self.wall_s=float('inf');self.stop_paths=[]
            if any(self.used[k]>limits[k] for k in limits):raise ValueError('Saved native caps exceeded')
        else:
            super().__init__(run,{},float('inf'),[])
            self.limits=limits
            atomic(run/'IDENTITY.json',dict(identity=identity,caps=limits))
            self.persist()
        self.calls=self.used

    def tick(self):
        self.storage(0)

    def confirm_call(self,key,count=1):
        super().confirm_call(key,count)
        self.persist()  # Preserve e.g. 7/50 completed substeps after interruption.

    def control_commit(self):
        self.commit(dict(live_controls=1,live_physics=50))


def finite_state(value):
    if any(not np.isfinite(np.asarray(v)).all() for v in value.values()):
        raise FloatingPointError('Nonfinite complete native state')


def query(policy,stats,pixels,joints,device):
    import torch
    values=observation_numpy(pixels,joints,stats)
    batch={k:torch.from_numpy(v[None]).to(device) for k,v in values.items()}
    policy.eval()
    with torch.inference_mode():pred=policy.predict_action_chunk(batch)
    raw=pred.detach().cpu().numpy()
    normalized=raw[0] if raw.shape==(1,16,2) else raw
    physical=(normalized[:6]*np.asarray(stats['action']['std'])+np.asarray(stats['action']['mean'])).astype(np.float32) if raw.shape==(1,16,2) else np.empty((0,2),np.float32)
    return normalized,physical,dict(normalized_input_sha256=batch_hash(values),raw_prediction_shape=list(raw.shape))


def episode(world,policy,stats,unit,storage,query_fn=query):
    """One attempt. All failure types preserve returned partial data, no replay."""
    candidates=Candidates(); actions=[]; attempted=[]; states=[]; predictions=[]; physical_queries=[]; cameras=[]; inputs=[]; pixels={}; initial_pixels={}
    disposition='UNKNOWN';success=False;failure=None;fingerprint=None;initial_success=False
    try:
        storage()
        delta=[0.,0.] if unit['condition']=='home' else [.03,0.]
        state=world.reset(unit['root'],delta)
        states.append(state)
        finite_state(state)
        fingerprint=digest(dict(integration=state['integration'].tolist(),
                                model_body_pos=world.model.body_pos.tolist(),model_body_quat=world.model.body_quat.tolist(),
                                target_xy=state['target_xy'].tolist(),target_yaw=state['target_yaw']))
        initial_success=state['dxy']<=.015 and state['yaw_error_deg']<=5
        if initial_success:
            disposition='INVALID'
        else:
            pixels=world.images()
            initial_pixels={k:v.copy() for k,v in pixels.items()}
            import hashlib
            def camera_hashes(p):
                if any(v.shape!=(224,224,3) or v.dtype!=np.uint8 or float(v.std())<1 for v in p.values()):
                    raise ValueError('Invalid camera observations')
                return {k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in p.items()}
            cameras.append(camera_hashes(pixels));queue=[]
            for step in range(1000):
                if not queue:
                    storage(2*1024**2)
                    if hasattr(world,'ledger'):world.ledger.charge('neural_calls')
                    normalized,physical,query_proof=query_fn(policy,stats,pixels,state['joint_state'],'cuda')
                    predictions.append(normalized.copy())
                    physical_queries.append(physical.copy())
                    inputs.append(query_proof)
                    if normalized.shape!=(16,2):raise ValueError('Native ACT H16/action2 required')
                    if not np.isfinite(normalized).all():raise FloatingPointError('Nonfinite complete H16 prediction')
                    candidates.inspect(physical)
                    queue=list(physical.copy())
                action=queue.pop(0)
                attempted.append(action.copy())
                state=world.step(world.live,action,'live')
                actions.append(action.copy());states.append(state)
                finite_state(state)
                if hasattr(world,'ledger'):world.ledger.control_commit()
                # World.step already exposes the production post-step record.
                # Rendering must not add mj_forward or advance integration.
                pixels=world.images();cameras.append(camera_hashes(pixels))
                success=state['dxy']<=.015 and state['yaw_error_deg']<=5
                if success:break
            disposition='VALID'
    except FiniteBoundsRefusal:
        disposition='VALID_FAILURE';success=False
    except BaseException as exc:
        failure=type(exc).__name__;disposition='UNKNOWN'
    arrays=dict(**candidates.arrays(),action_xy=np.asarray(actions,np.float32).reshape(-1,2),
                attempted_action_xy=np.asarray(attempted,np.float32).reshape(-1,2),
                native_state=np.asarray([x['integration'] for x in states]),
                dxy=np.asarray([x['dxy'] for x in states]),yaw_error_deg=np.asarray([x['yaw_error_deg'] for x in states]))
    arrays.update({f'raw_prediction_{i:04}':v for i,v in enumerate(predictions)})
    arrays.update({f'raw_physical_{i:04}':v for i,v in enumerate(physical_queries)})
    arrays.update({f'initial_{k}':v for k,v in initial_pixels.items()})
    arrays.update({f'last_{k}':v for k,v in pixels.items()})
    arrays.update(initial_model_body_pos=world.model.body_pos.copy(),initial_model_body_quat=world.model.body_quat.copy())
    if states:
        arrays.update(initial_target_xy=states[0]['target_xy'],initial_target_yaw=np.asarray(states[0]['target_yaw']),
                      joint_states=np.asarray([x['joint_state'] for x in states]))
    result=dict(unit=unit,status=disposition,success=success,initial_success=bool(initial_success),
                initial_state_sha256=fingerprint,candidate_metric=candidates.counts(len(actions)),
                controls=len(actions),error_type=failure,camera_hashes=cameras,query_inputs=inputs)
    return result,arrays


def run(root,contract,directory,training,publish,storage,*,boundary=lambda *args:None):
    c=read(contract);_,manifest,_=ready(root,c)
    if c['legal_metric']!=METRIC:raise ValueError('Unsupported legality definition')
    world_path=asset(root,c['world'])
    if sha(world_path)!=WORLD_SHA:raise ValueError('Qualified cloud World source differs')
    scene=asset(root,c['scene'])
    for ref in c['native_assets']:asset(root,ref)
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    if (directory/'FINAL.json').exists():return read(directory/'FINAL.json')
    for u in units(c):
        opened=directory/(u['id']+'.OPENED.json');res=directory/(u['id']+'.RESULT.json')
        if (directory/(u['id']+'.STORAGE_UNKNOWN.json')).exists() or (opened.exists() and (not res.exists() or read(res)['status']=='UNKNOWN')):
            raise ValueError('Unresolved opened unit cannot replay')
    import torch
    from research.pusht_act_pool_20261021.portable_unit import vendor_act,state
    finals={a:read(Path(training)/a/'FINAL.json') for a in c['arms']}
    if finals['C0']['theta0']!=finals['C1']['theta0']:raise ValueError('Different initial models')
    model=vendor_act.make_model(c['seed'],asset(root,c['initial_model']['config']),asset(root,c['initial_model']['backbone']))
    spec=importlib.util.spec_from_file_location('mx_qualified_world',world_path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    ledger=Ledger(directory/'native_ledger',digest(c),storage);world=None
    try:
        world=module.World(dict(scene=str(scene)),ledger)
        loaded=None
        for unit in units(c):
            if (directory/(unit['id']+'.RESULT.json')).exists():continue
            if (directory.parent/'STOP').exists():return dict(status='PAUSED_AT_EPISODE_BOUNDARY')
            arm=unit['arm']
            if loaded!=arm:
                final=finals[arm];checkpoint=Path(final['checkpoint'])
                if final['step']!=250 or sha(checkpoint)!=final['provider']['sha256']:raise ValueError('Exact final250 required')
                value=torch.load(checkpoint,map_location='cpu',weights_only=False)
                if value['step']!=250 or value['identity']!=final['identity']:raise ValueError('Wrong capsule')
                model.load_state_dict(value['model'],strict=True);model.eval();model.reset();del value;loaded=arm
            open_unit(directory,unit)
            ledger.begin_unit(unit['id'])
            vendor_act.seed_all(unit['root']+1000000+c['seed'])
            model.reset()
            before=dict(ledger.calls)
            result,arrays=episode(world,model,manifest['stats'],unit,storage)
            result['actual_native_counts']={k:v-before.get(k,0) for k,v in ledger.calls.items()}
            trajectory=directory/(unit['id']+'.npz')
            with trajectory.open('xb') as out:np.savez_compressed(out,**arrays)
            result['trajectory_sha256']=sha(trajectory)
            result['trajectory_path']=trajectory.name
            # Keep local evidence before attempting provider writes.
            record(directory,unit,result)
            try:
                publish(trajectory,unit['id']+'-TRAJECTORY')
                publish(directory/(unit['id']+'.RESULT.json'),unit['id']+'-RESULT')
            except BaseException as exc:
                atomic(directory/(unit['id']+'.STORAGE_UNKNOWN.json'),dict(error_type=type(exc).__name__))
                raise
            if result['status']=='UNKNOWN':raise RuntimeError('Native unit UNKNOWN: '+str(result['error_type']))
            if not (directory.parent/'STOP').exists():boundary('episode',unit['id'])
        result=analyze(c,directory);result['native_charged_cumulative']=ledger.used
        result['native_confirmed_cumulative']=ledger.confirmed
        atomic(directory/'FINAL.json',result);publish(directory/'FINAL.json','EVALUATION-FINAL')
        return result
    finally:
        if world is not None:world.close()
