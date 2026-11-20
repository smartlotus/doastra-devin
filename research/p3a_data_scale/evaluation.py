"""New96-unit orchestration of the previously qualified ACT16→6 evaluator.

Only FULL inputs are used. No legacy unnormalized evaluator is called.
"""
from pathlib import Path
import gc
from research.bounded_evidence_io import write_json as write
from research.matched_labeler.budget import read
from .ledger import StageClosed


class EvaluationBudget:
    def __init__(self,parent):
        self.parent=parent;self.c=parent.c;self.run=parent.run
        self.s=parent.s
        self.s.setdefault('actual',dict(attempts=0,controls=0,physics=0,renders=0,queries=0))
        self.s.setdefault('evaluation_completed',{})
    def tick(self,force=False):
        caps=dict(attempts=96,controls=96000,physics=4800000,renders=192384,queries=16032)
        if any(self.s['actual'].get(k,0)>v for k,v in caps.items()):raise StageClosed('Finite evaluation native call cap')
        self.parent.tick(force)
    def reserve(self,key,counts):
        if counts!=dict(attempts=1):raise ValueError('Only one pre-reserved evaluation attempt')
        if self.s['actual']['attempts']>=96:raise StageClosed('96evaluationattempts')
        self.parent.reserve(key)
        self.s['actual']['attempts']+=1;self.parent.persist()
    def commit(self):self.tick();self.parent.commit()
    def storage(self,temp=0):return self.parent.storage(temp)
    def stopping(self):return self.parent.stopping()


def evaluate(c,parent,selection):
    import mujoco
    from research.state_robust_visual_control_20261018.recovery_evaluation import installed_hooks
    b=EvaluationBudget(parent)
    def counted(name,limit,original):
        def call(*args,**kwargs):
            if b.s['actual'].get(name,0)>=limit:raise StageClosed('Evaluation setup call cap:'+name)
            b.s['actual'][name]=b.s['actual'].get(name,0)+1;b.parent.persist();b.tick()
            return original(*args,**kwargs)
        return call
    replacements=[(mujoco,'mj_resetDataKeyframe',counted('resets',96,mujoco.mj_resetDataKeyframe)),
        (mujoco,'mj_forward',counted('forwards',192,mujoco.mj_forward))]
    with installed_hooks(replacements):return _evaluate(c,parent,selection)


def _evaluate(c,parent,selection):
    import torch
    from spatial.backend import RealBackend
    from research import short01_act_model_20261017 as act
    from research.state_robust_visual_control_20261018 import recovery_evaluation as qualified
    from research.state_robust_visual_control_20261018 import recovery_runtime as rt
    b=EvaluationBudget(parent);native=None;policy=None
    try:
        parent.require_clean_pause()
        if parent.s['eval_model_constructions']>=c['evaluation_model_constructors']:raise StageClosed('Eval model construction cap')
        parent.reserve('eval:constructACT',eval_model_constructions=1)
        policy=qualified.metered_constructor('P3A_ACT',lambda:act.make_model(7101),b);parent.commit()
        if parent.s['eval_environment_constructions']>=c['evaluation_environment_constructors']:raise StageClosed('Eval environment construction cap')
        parent.reserve('eval:constructNative',eval_environment_constructions=1)
        backend=qualified.metered_constructor('P3A_RealBackend',lambda:RealBackend('cuda'),b);parent.commit()
        native=qualified.NativeRecorder(backend,b,qualified.restored_pairs(b.s['evaluation_completed']))
        original_recorded_step=backend.env.step
        native.attempted_actions=[];native.completed_actions=[]
        def action_tap(action):
            import numpy as np
            native.attempted_actions.append(np.asarray(action,np.float32).copy())
            value=original_recorded_step(action)
            native.completed_actions.append(np.asarray(action,np.float32).copy())
            return value
        backend.env.step=action_tap
        for item in c['model_order']:
            prefix='NEW'+str(item['size']);key=item['key'];asset=read(parent.run/'models'/key/'RESULT.json')
            if rt.sha(asset['inference_path'])!=asset['inference_sha256']:raise ValueError('Inference asset changed')
            state=torch.load(asset['inference_path'],map_location='cpu',weights_only=False)
            if state['key']!=key or state['step']!=5000 or state['contract_digest']!=c['digest']:raise ValueError('Wrong final model')
            if state['stats']!=selection['stats']:raise ValueError('Inference/train normalization differs')
            policy.load_state_dict(state['model'],strict=True);policy.eval();policy.reset();del state
            for root in c['dev_roots']:
                for condition in [dict(id='home',kind='home',delta=[0.,0.]),dict(id='target_x_p030',kind='target',delta=[.03,0.])]:
                    parent.require_clean_pause()
                    ukey=qualified.unit_key(prefix,'FULL',item['seed'],root,condition['id'])
                    if ukey in b.s['evaluation_completed']:
                        qualified.saved_row(b.s['evaluation_completed'][ukey]);continue
                    native.attempted_actions=[];native.completed_actions=[]
                    try:row=qualified.episode(b,native,policy,selection['stats'],prefix,'FULL',item['seed'],root,condition)
                    except BaseException:
                        import hashlib
                        from research.matched_labeler.packet import dump
                        parent.storage(16*1024**2)
                        dump(parent.run/'evaluation_partial'/hashlib.sha256(ukey.encode()).hexdigest(),dict(
                            key=ukey,status='INCOMPLETE_UNKNOWN_NO_REPLAY',states=native.states,
                            attempted_actions=native.attempted_actions,completed_actions=native.completed_actions,
                            camera_receipts=native.camera_receipts,initial_pixels={k:native.first_obs[k] for k in ('cam_top','cam_side')} if native.first_obs else None,
                            last_pixels={k:native.last_obs[k] for k in ('cam_top','cam_side')} if native.last_obs else None))
                        raise
                    import numpy as np
                    entry=b.s['evaluation_completed'][ukey]
                    with np.load(Path(entry['receipt']).with_suffix('.npz'),allow_pickle=False) as saved:
                        if not np.array_equal(saved['action_xy'],np.asarray(native.completed_actions,np.float32).reshape(-1,2)):
                            raise ValueError('Actual native action tap differs from saved queued lanes')
                    write(parent.run/'heartbeat.json',dict(stage='evaluation',unit=ukey,done=len(b.s['evaluation_completed']),planned=96),replace=True)
                    print(__import__('json').dumps(dict(unit=ukey,success=row['success'],controls=row['steps'])),flush=True)
        rows=[qualified.saved_row(v) for v in b.s['evaluation_completed'].values()]
        if len(rows)!=96:raise ValueError('Incomplete96-unit comparison')
        write(parent.run/'EVALUATION_RESULT.json',dict(contract_digest=c['digest'],rows=rows,status='CAPTURE_COMPLETE_PENDING_SAVED_AUDIT'))
        write(parent.run/'PAIRED_INITIAL_IDENTITIES.json',native.pairs)
        return rows
    finally:
        if native is not None:native.close()
        if policy is not None:policy.cpu()
        gc.collect();torch.cuda.empty_cache()
