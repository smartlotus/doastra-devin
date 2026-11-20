import argparse,copy,json
from pathlib import Path
from research.skill_recovery import common,cycle_control
from research.angular_supervision.runtime import Paused,wait_resource
from research.g2_diagnostic import control as shared
from research.baseline_stability.training import load_checkpoint
from . import config,train

def equal(a,b):
    import numpy as np,torch
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a,b)
    if isinstance(a,np.ndarray):return isinstance(b,np.ndarray) and np.array_equal(a,b)
    if isinstance(a,dict):return isinstance(b,dict) and a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return type(a)==type(b) and len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b

def native():
    from research.p1_closeout.contract import digest
    cfg=config.build();cfg.pop('digest');cfg.update(engineering_only=True,updates=8,max_attempted_updates=8,checkpoint_every=4);cfg['digest']=digest(cfg)
    base=config.ROOT/'.runtime/nonlinear_geometry_native_20261013_v2'
    if (base/'continuous/RESULT.json').exists():raise ValueError('completed native qualification retained')
    results=[]
    for name in ('continuous','resumed'):
        target=base/name
        if name=='resumed':
            try:
                with common.worker_session(target,stage='nonlinear native pause',device='cuda:0'):train.fit(cfg,target,request_stop_after=4)
                raise ValueError('native STOP missed')
            except Paused:pass
            saved=load_checkpoint(target)[1];before=common.sha256_file(target/saved['file'])
            cycle_control.resume(target,note='authorized isolated optimizer-boundary resume')
        with common.worker_session(target,stage='nonlinear native GPU',device='cuda:0'):results.append(train.fit(cfg,target))
        if name=='resumed' and common.sha256_file(target/saved['file'])!=before:raise ValueError('saved native checkpoint altered')
    a,_=load_checkpoint(base/'continuous');b,_=load_checkpoint(base/'resumed')
    for key in ('head','optimizer','python_rng','numpy_rng','torch_rng','cuda_rng','sampler_rng'):
        if not equal(a[key],b[key]):raise ValueError('native exact resume mismatch:'+key)
    if any(r['updates']!=8 or r['attempted_updates']!=8 for r in results):raise ValueError('native repeated/lost updates')
    config.REPORT.mkdir(parents=True,exist_ok=True)
    current=config.REPORT/'NATIVE_ACCEPTANCE.json';history=config.REPORT/'native_history/attempt001.json'
    if current.exists() and not history.exists():
        import shutil
        history.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(current,history)
    common.write_json(config.REPORT/'NATIVE_ACCEPTANCE.json',{'status':'PASS','sources':config.sources(),'gpu':results[0]['gpu'],'continuous_vs_resume':'8 versus4+4 optimizer updates;model,optimizer and all RNG exact;step4 checkpoint unchanged','formal_updates_started':0,'native_updates':16,'native_episodes':0})
    print('Native nonlinear GPU pause/resume PASS;formal2000-update probe not started.')

def run():
    cfg=config.load();config.validate(cfg);target=config.RUN
    state=common.read_json(target/'PIPELINE_STATE.json')
    if state['status']=='COMPLETE' or state['contract_digest']!=cfg['digest']:raise ValueError('completed/mismatched probe retained')
    try:
        with common.worker_session(target,stage='nonlinear geometry diagnostic',device='cuda:0'):
            state.update(status='RUNNING');common.write_json(target/'PIPELINE_STATE.json',state)
            wait_resource(target)
            try:result=train.fit(cfg,target)
            except Paused as e:state.update(status='PAUSED',pause_reason=str(e));common.write_json(target/'PIPELINE_STATE.json',state);return
            common.write_json(config.REPORT/'RESULT.json',result)
            state.update(status='COMPLETE',reading=result['reading'],result_sha256=common.sha256_file(target/'RESULT.json'),completed_utc=common.now_utc());common.write_json(target/'PIPELINE_STATE.json',state)
    except BaseException as e:
        state.update(status='FAILED',last_error=f'{type(e).__name__}:{e}');common.write_json(target/'PIPELINE_STATE.json',state);raise

def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument('action',choices=['native','prepare','launch','run','pause','resume','status','monitor']);p.add_argument('--user-note');p.add_argument('--once',action='store_true');a=p.parse_args(argv)
    if a.action=='native':return native()
    if a.action=='prepare':
        cfg=config.prepare();common.write_json(config.RUN/'PIPELINE_STATE.json',{'status':'READY','contract_digest':cfg['digest'],'current_stage':'2000-update nonlinear diagnostic','current_run':str(config.RUN),'stages':{}});print({'status':'PREPARED_NOT_LAUNCHED','digest':cfg['digest']});return
    if a.action=='status':print(shared.status(config.RUN));return
    if a.action=='monitor':
        from research.p1_closeout import monitor
        return monitor.main(['--run',str(config.RUN)]+(['--once'] if a.once else []))
    if a.action=='pause':print(cycle_control.request_pause(config.RUN,note='User requested nonlinear diagnostic pause'));return
    if not a.user_note:raise ValueError('explicit user-authorized run/resume note required')
    if a.action in ('launch','resume'):
        import psutil
        cfg=config.load();config.validate(cfg)
        with common.worker_session(config.RUN/'dispatch',stage='nonlinear launch reservation'):
            current=shared.status(config.RUN)
            expected=['READY'] if a.action=='launch' else ['PAUSED','FAILED']
            if current['status'] not in expected or any(current[k] for k in ('owner_alive','dispatch_alive','launcher_alive')):raise ValueError('only matching inactive unfinished run can dispatch')
            if a.action=='resume':
                if (config.ROOT/'STOP').exists():raise ValueError('global STOP retained')
                cycle_control.resume(config.RUN,note=a.user_note)
            state=common.read_json(config.RUN/'PIPELINE_STATE.json');state.update(status='STARTING');common.write_json(config.RUN/'PIPELINE_STATE.json',state)
            common.detach_entry('research.p1_closeout.pipeline',['nonlinear-geometry','run','--user-note',a.user_note,'--detach'],config.RUN)
            d=common.read_json(config.RUN/'DISPATCH.json');d['created']=psutil.Process(d['pid']).create_time();common.write_json(config.RUN/'DISPATCH.json',d)
        return
    return run()

if __name__=='__main__':main()
