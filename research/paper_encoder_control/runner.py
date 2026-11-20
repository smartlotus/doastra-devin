from pathlib import Path
import time,hashlib
import numpy as np
from research.skill_recovery import common,rollout,teacher_feature_bridge as bridge
from research.p1_closeout.evaluation import summarize
from research.fte_followup.recovery_validation import ResetGuard,physical_initial_state
from research.angular_supervision.runtime import Budget,Paused,progress
from research.perception_lifecycle.probe import bound_release
from . import config,model,data

class TrainBudget(Budget):
    def __init__(self,run,ceiling,target,pause_at=None):
        super().__init__(run,1.);self.ceiling=ceiling;self.target=target;self.pause_at=pause_at
        self.counter_path=Path(run)/'UPDATE_ATTEMPTS.json'
        self.counter=config.read(self.counter_path) if self.counter_path.exists() else {'attempted':0}
    def clock(self):return time.perf_counter()
    def exhausted(self):
        self.account()
        scopes=[self.run,*[p for p in self.run.parents if p.is_relative_to(config.ROOT)]]
        if any((p/'STOP').exists() for p in scopes):return True
        if self.counter['attempted']>=self.ceiling:
            common.write_json(self.run/'BUDGET_EXHAUSTED.json',{'attempted_updates':self.counter['attempted']})
            return True
        self.counter['attempted']+=1;common.write_json(self.counter_path,self.counter);return False
    def charge(self,kind,seconds):
        self.account();progress(self.run,'untrained-encoder head training',updates=self.counter['attempted'],updates_planned=self.target)
        if self.pause_at is not None and self.counter['attempted']==self.pause_at:
            common.write_json(self.run/'STOP',{'reason':'native pause qualification'})

def train(cfg,run,seed,*,target=3000,pause_at=None):
    data.initialize_stage(run,seed)
    budget=TrainBudget(run,cfg['max_train_attempts_per_seed'],target,pause_at)
    try:
        pointer=Path(run)/'HEAD_POINTER_FULL.json'
        committed=config.read(pointer)['step'] if pointer.exists() else 0
        if committed>target:raise ValueError('target below committed updates')
        result=bridge.train_head(run=run,stage='full',budget=budget,limit=target-committed)
        if result['updates_done']!=target:raise Paused('head paused with exact sampler/optimizer checkpoint')
        result.update(contract_digest=cfg['digest'],attempted_updates=budget.counter['attempted'],encoder_sha256=common.sha256_file(config.MODEL))
        common.write_json(Path(run)/'RESULT.json',result);return result
    finally:budget.account()

def evaluate(cfg,run,seed,training_run,*,steps=None,resets=None,record_banks=False,fixed_banks=None):
    from spatial.backend import RealBackend
    run=Path(run);budget=Budget(run,1.);rows=[];calls_path=run/'CALLS.json'
    calls=config.read(calls_path) if calls_path.exists() else {'attempted':0};backend=server=None
    try:
        for entry in (cfg['resets'] if resets is None else resets):
            key=f'untrained_{seed}|home|{entry["seed"]}';saved=common.episode_unit(run,'evaluation',key)
            if saved:rows.append(saved[0]);continue
            if calls['attempted']-sum(r['generations'] for r in rows)>cfg['retry_allowance_calls']:
                raise Paused('fixed recomputation allowance exhausted')
            budget.tick();backend=RealBackend('cuda');server=model.Server(cfg,Path(training_run));chunks=[];receipts=[]
            class Counted:
                def synchronize(self):server.synchronize()
                def chunk(self,window):
                    index=len(chunks);physical_sha,_=physical_initial_state(backend)
                    if fixed_banks is not None:
                        bank=fixed_banks[index]
                        if bank['physical_sha256']!=physical_sha:raise ValueError('native bank physics differ')
                        material=bank['arrays']
                        window=[{cam:material[cam][i].copy() for cam in ('cam_top','cam_side')}|
                            {n:float(material['joint_state'][i,j]) for j,n in enumerate(common.STATE_NAMES)} for i in range(2)]
                    if record_banks:
                        material={cam:np.stack([np.asarray(f[cam]) for f in window]) for cam in ('cam_top','cam_side')}
                        material['joint_state']=np.asarray([[f[n] for n in common.STATE_NAMES] for f in window])
                        common.episode_unit(run,'native_banks',str(index),row={'physical_sha256':physical_sha},arrays=material)
                    if calls['attempted']>=cfg['max_eval_calls_per_seed']:raise Paused('fixed serving-call ceiling')
                    calls['attempted']+=1;common.write_json(calls_path,calls)
                    receipts.append([{cam:{'sha256':hashlib.sha256(np.asarray(f[cam]).tobytes()).hexdigest(),'std':float(np.asarray(f[cam]).std())} for cam in ('cam_top','cam_side')} for f in window])
                    if any(v['std']<2 for f in receipts[-1] for v in f.values()):raise ValueError('unhealthy serving camera')
                    result=server.chunk(window);chunks.append(result.copy());return result
            guard=ResetGuard(backend,entry['initial_state_sha256'])
            def callback(event):
                budget.account();progress(run,'untrained-encoder evaluation',episodes_done=len(rows),episodes_planned=len(cfg['resets']),reset_seed=entry['seed'],episode_step=event['step'])
            row,a=rollout.trajectory(guard,Counted(),condition=common.condition_for_cell('home'),reset_seed=entry['seed'],
                inference_seed=1000000+entry['seed'],mode='h6',horizon=6,executed_length=6,
                max_steps=cfg['max_steps'] if steps is None else steps,on_replan=callback)
            a['raw_chunks6']=np.stack(chunks)
            if not np.array_equal(a['raw_chunks6'].reshape(-1,2)[:row['steps']],a['action_xy']):raise ValueError('served lanes differ from executed actions')
            common.atomic_npz(run/'initial_states'/f'{entry["seed"]}.npz',**guard.initial)
            row.update(model=f'untrained_{seed}',initial_state_sha256=entry['initial_state_sha256'],camera_receipts=receipts,
                encoder_sha256=common.sha256_file(config.MODEL),contract_digest=cfg['digest'],teacher_queries=0,native_banked_input=fixed_banks is not None)
            common.episode_unit(run,'evaluation',key,row=row,arrays=a);rows.append(row)
            server.close();server=None;bound_release(backend);backend=None;budget.tick()
        result={'status':'COMPLETE','rows':rows,'summary':summarize(rows),'attempts':calls,'contract_digest':cfg['digest']}
        common.write_json(run/'RESULT.json',result);return result
    finally:
        if server is not None:server.close()
        if backend is not None:bound_release(backend)
        budget.account()
