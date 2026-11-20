from pathlib import Path
import time
import numpy as np
from research.skill_recovery import common,rollout,teacher_feature_bridge as bridge
from research.p1_closeout import training
from research.p1_closeout.evaluation import summarize
from research.fte_followup.recovery_validation import ResetGuard
from research.angular_supervision.runtime import Budget,Paused,progress
from research.perception_lifecycle.probe import bound_release
from . import config,model,data


def train(cfg,run,seed,*,updates=None,pause_at=None):
    training.build=model.build;training.Windows=data.CachedWindows;training.Budget=Budget
    def report(path,stage,**v):
        progress(path,stage.replace('imagenet_frozen','R3M frozen'),**v)
        if pause_at is not None and v.get('updates')==pause_at:
            common.write_json(Path(path)/'STOP',{'reason':'native training pause acceptance'})
    training.progress=report
    return training.train(cfg,run,'imagenet_frozen',seed,updates=updates)


def evaluate(cfg,run,seed,training_run,*,steps=None,resets=None,record_banks=False,fixed_banks=None):
    import torch
    from spatial.backend import RealBackend
    run=Path(run);budget=Budget(run,1.);rows=[];calls_path=run/'CALLS.json'
    calls=config.read(calls_path) if calls_path.exists() else {'attempted':0}
    backend=server=None
    try:
        for entry in (cfg['resets'] if resets is None else resets):
            key=f'r3m_{seed}|home|{entry["seed"]}';saved=common.episode_unit(run,'evaluation',key)
            if saved:rows.append(saved[0]);continue
            used=sum(r['generations'] for r in rows)
            if calls['attempted']-used>200:raise Paused('fixed R3M replay allowance exhausted')
            budget.tick();backend=RealBackend('cuda');server=model.Server(cfg,Path(training_run));chunks=[];receipts=[]
            class Counted:
                def synchronize(self):server.synchronize()
                def chunk(self,window):
                    # Only the isolated native caller supplies banks. Formal
                    # evaluation always uses the live window and no bank override.
                    from research.fte_followup.recovery_validation import physical_initial_state
                    index=len(chunks)
                    physical_sha,physical=physical_initial_state(backend)
                    if fixed_banks is not None:
                        bank=fixed_banks[index]
                        if bank['physical_sha256']!=physical_sha:raise ValueError('native bank physical admission differs')
                        material=bank['arrays']
                        window=[{cam:material[cam][i].copy() for cam in ('cam_top','cam_side')}|
                                {n:float(material['joint_state'][i,j]) for j,n in enumerate(common.STATE_NAMES)} for i in range(2)]
                    if record_banks:
                        material={cam:np.stack([np.asarray(f[cam]) for f in window]) for cam in ('cam_top','cam_side')}
                        material['joint_state']=np.asarray([[f[n] for n in common.STATE_NAMES] for f in window])
                        common.episode_unit(run,'native_banks',str(index),row={'physical_sha256':physical_sha},arrays=material)
                    if calls['attempted']>=cfg['max_eval_calls_per_seed']:raise Paused('R3M attempted-forward ceiling')
                    calls['attempted']+=1;common.write_json(calls_path,calls)
                    result=server.chunk(window);chunks.append(result.copy())
                    receipts.append([{cam:{'sha256':__import__('hashlib').sha256(np.asarray(f[cam]).tobytes()).hexdigest(),'std':float(np.asarray(f[cam]).std())} for cam in ('cam_top','cam_side')} for f in window])
                    if any(v['std']<2 for f in receipts[-1] for v in f.values()):raise ValueError('unhealthy R3M camera')
                    return result
            guard=ResetGuard(backend,entry['initial_state_sha256'])
            def callback(e):
                budget.account();progress(run,'R3M evaluation',episodes_done=len(rows),episodes_planned=len(cfg['resets']),seed=entry['seed'],episode_step=e['step'],pause_requested=(run/'STOP').exists())
            row,a=rollout.trajectory(guard,Counted(),condition=common.condition_for_cell('home'),reset_seed=entry['seed'],
                inference_seed=1000000+entry['seed'],mode='h6',horizon=6,executed_length=6,max_steps=cfg['max_steps'] if steps is None else steps,on_replan=callback)
            a['raw_chunks6']=np.stack(chunks)
            if not np.array_equal(a['raw_chunks6'].reshape(-1,2)[:row['steps']],a['action_xy']):raise ValueError('R3M action provenance drift')
            common.atomic_npz(run/'initial_states'/f'{entry["seed"]}.npz',**guard.initial)
            row.update(model=f'r3m_{seed}',initial_state_sha256=entry['initial_state_sha256'],camera_receipts=receipts,backbone_sha256=common.sha256_file(config.MODEL),contract_digest=cfg['digest'],teacher_queries=0,native_banked_input=fixed_banks is not None)
            common.episode_unit(run,'evaluation',key,row=row,arrays=a);rows.append(row)
            server.close();server=None;bound_release(backend);backend=None;budget.tick()
        result={'status':'COMPLETE','rows':rows,'summary':summarize(rows),'attempts':calls,'contract_digest':cfg['digest']}
        common.write_json(run/'RESULT.json',result);return result
    finally:
        if server is not None:server.close()
        if backend is not None:bound_release(backend)
        budget.account()


def cost(cfg,run,training_run):
    import torch
    run=Path(run);budget=Budget(run,.25);torch.cuda.reset_peak_memory_stats();started=time.perf_counter()
    server=model.Server(cfg,Path(training_run));load_ms=(time.perf_counter()-started)*1000
    original=data.OriginalWindows(cfg);episode,anchor=original.pools['train'][0];window=bridge.window_observation(original.arrays[episode],anchor)
    times=[];counter_path=run/'CALLS.json'
    counter=config.read(counter_path) if counter_path.exists() else {'attempted':0}
    evaluation=run.parent.parent/'evaluation'/run.name
    evaluation_calls=config.read(evaluation/'CALLS.json')['attempted'] if (evaluation/'CALLS.json').exists() else 0
    committed=sum(config.read(p)['row']['generations'] for p in (evaluation/'units/evaluation').glob('*.json'))
    if evaluation_calls-committed+counter['attempted']>200:raise Paused('fixed shared R3M recomputation allowance')
    try:
        for i in range(111):
            if evaluation_calls+counter['attempted']>=17011:raise Paused('fixed combined R3M forward ceiling')
            counter['attempted']+=1;common.write_json(counter_path,counter)
            server.synchronize();start=time.perf_counter();result=server.chunk(window);server.synchronize();times.append((time.perf_counter()-start)*1000)
            if result.shape!=(6,2) or not np.isfinite(result).all():raise ValueError('R3M timing output differs')
            budget.account();progress(run,'R3M timing',samples_done=i+1,samples_planned=111)
        warm=times[11:];result={'status':'COMPLETE','warm_raw_ms':warm,'warm_ms_p50':float(np.median(warm)),'warm_ms_p95':float(np.percentile(warm,95)),
            'model_load_ms':load_ms,'cold_first_call_ms':times[0],'parameters_total':sum(p.numel() for p in server.model.parameters()),
            'cuda_peak_allocated_bytes':torch.cuda.max_memory_allocated(),'hardware':torch.cuda.get_device_name(),'torch':torch.__version__,
            'protocol':cfg['cost'],'whole_robot_frequency_claim':False,'contract_digest':cfg['digest'],'attempted_calls':counter['attempted']}
        common.write_json(run/'RESULT.json',result);budget.tick();return result
    finally:server.close();budget.account()
