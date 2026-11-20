"""Bounded engineering checks in .runtime; never scientific training/evaluation."""
import argparse
import copy
import json
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
from research.skill_recovery import common, cycle_control, rollout, teacher_feature_bridge as bridge
from . import contract, training, evaluation
from .runtime import progress, Budget


DEFAULT=contract.ROOT/'.runtime/p1_rehearsal_20261008'


def real(run):
    import torch
    from spatial.backend import RealBackend
    cfg=contract.read(contract.PLAN/'CONTRACT.json')
    run=Path(run).resolve();run.relative_to(contract.ROOT/'.runtime')
    results={}
    with common.worker_session(run,stage='P1 bounded real rehearsal',device='cuda'):
        torch.use_deterministic_algorithms(True)
        for arm in cfg['arms']:
            target=run/arm;target.mkdir(parents=True,exist_ok=True)
            with common.worker_session(target,stage='bounded BC train'):
                training.train(cfg,target,arm,6101,updates=1)
            saved=training.load_checkpoint(target/'CHECKPOINT.json')
            assert saved['step']==1 and saved['optimizer']['state']
            from .model import Server
            served=Server(cfg,arm,target/'CHECKPOINT.json')
            entry=contract.read(contract.FTE_RUNS[0]/'FTE_SPLIT.json')['train'][0]
            arrays,_=bridge.load_episode_arrays(cfg['receipt'],entry)
            values=served.chunk(bridge.window_observation(arrays,0));served.synchronize()
            assert values.shape==(6,2) and np.isfinite(values).all()
            results[arm]={'optimizer_updates':1,'action_shape':list(values.shape),'finite':True,
                'parameter_count':sum(p.numel() for p in served.model.parameters()),
                'peak_allocated_bytes':torch.cuda.max_memory_allocated()}
            evaluation.close(served)
        # Use the real new training path for a pause/resume within incomplete updates.
        target=run/'pause_resume';target.mkdir(parents=True,exist_ok=True)
        class InterruptBudget(Budget):
            def __init__(self,*args):super().__init__(*args);self.calls=0
            def tick(self):
                self.calls+=1
                if self.calls==2:cycle_control.request_pause(self.run,note='bounded engineering pause')
                return super().tick()
        original=training.Budget
        try:
            training.Budget=InterruptBudget
            with common.worker_session(target,stage='bounded pause'):
                assert training.train(cfg,target,'imagenet_frozen',6101,updates=2) is None
        finally:training.Budget=original
        assert training.load_checkpoint(target/'CHECKPOINT.json')['step']==1
        before=common.read_json(target/'budget_ledger.json')['spent_seconds']
        cycle_control.resume(target,note='bounded engineering resume')
        with common.worker_session(target,stage='bounded resume'):
            training.train(cfg,target,'imagenet_frozen',6101,updates=2)
        assert training.load_checkpoint(target/'CHECKPOINT.json')['step']==2
        assert common.read_json(target/'budget_ledger.json')['spent_seconds']>=before
        results['pause_resume']={'paused_step':1,'resumed_step':2,'budget_retained':True}
        backend=RealBackend('cuda')
        try:
            # Materialize the full reset schedule without querying a policy or stepping an episode.
            states=evaluation.materialize(cfg,run/'states',backend)
            assert len(states['resets'])==100
            entry=states['resets'][0]
            from research.fte_followup.recovery_validation import ResetGuard
            guard=ResetGuard(backend,entry['initial_state_sha256'])
            hold=evaluation.Hold(backend)
            row,arrays=rollout.trajectory(guard,hold,condition=common.condition_for_cell('home'),
                reset_seed=entry['seed'],inference_seed=101,mode='h6',horizon=6,max_steps=3)
            assert row['steps']==3 and np.isfinite(arrays['action_xy']).all()
            np.testing.assert_array_equal(arrays['action_xy'],np.tile(arrays['action_xy'][0],(3,1)))
            common.episode_unit(run,'smoke','hold3',row=row,arrays=arrays)
            assert common.episode_unit(run,'smoke','hold3')[0]==row
            results['simulation']={'new_resets_materialized':100,'physics_fingerprint_checked':True,
                                   'hold_steps':3,'same_committed_unit_reloaded':True}
            for index in range(2):
                source=contract.FTE_RUNS[index]
                server=bridge.FTE6Server(contract.read(source/'BRIDGE_CONFIG.json'),cfg['fte_checkpoints'][index],device='cuda',run_dir=source)
                obs=backend.reset(common.condition_for_cell('home'),entry['seed'])
                chunk=server.chunk([obs,obs]);server.synchronize()
                assert chunk.shape==(6,2) and np.isfinite(chunk).all()
                assert not hasattr(server.teacher.policy.diffusion,'unet')
                results[f'fte_{index}']={'finite_forward':True,'denoiser_absent':True}
                evaluation.close(server)
            teacher=rollout.TeacherSixServer('cuda')
            chunk=teacher.chunk([obs,obs]);teacher.synchronize()
            assert chunk.shape==(6,2) and np.isfinite(chunk).all()
            evaluation.close(teacher)
            results['ddpm_teacher']={'finite_six_action_forward':True}
        finally:backend.close()
        # MDN and second-task paths get small actual checks, not long-term experiments.
        from .long_term import cached_train, second_task
        gen=run/'mixture';gen.mkdir(parents=True,exist_ok=True)
        assert cached_train(cfg,gen,6101,limit=2)['updates']==2
        cube=run/'cube';cube.mkdir(parents=True,exist_ok=True)
        result=second_task(cfg,cube,count=1,max_steps=2)
        assert len(result['rows'])==5
        results['long_term']={'mixture_updates':2,'cube_attempts':5,'cube_steps_max':2,
                              'scientific_method_or_transfer_claim':False}
    common.write_json(run/'REHEARSAL.json',{'status':'PASS','results':results,
        'scope':'isolated short engineering rehearsal; no formal P1 train/test completed',
        'contract_digest':cfg['digest'],'sources':contract.source_identity()})
    print('P1 real engineering rehearsal PASS',flush=True)


def lifecycle_worker(run):
    run=Path(run).resolve();run.relative_to(contract.ROOT/'.runtime')
    with common.worker_session(run,stage='detached CPU lifecycle rehearsal'):
        rows=[]
        for index in range(80):
            saved=common.episode_unit(run,'cpu',str(index))
            if saved:rows.append(saved[0]);continue
            if (run/'STOP').exists():
                common.write_json(run/'PAUSE_REQUEST.json',{'committed_units':len(rows)});return
            time.sleep(.15)
            row={'index':index};common.episode_unit(run,'cpu',str(index),row=row,arrays={'value':np.asarray([index])})
            rows.append(row);progress(run,'detached CPU rehearsal',episodes_done=len(rows),episodes_planned=80)
        common.write_json(run/'RESULT.json',{'status':'COMPLETE','units':rows})


def lifecycle_check(run):
    run=Path(run).resolve();run.relative_to(contract.ROOT/'.runtime')
    if run.exists():raise ValueError('lifecycle check requires a fresh isolated directory')
    command=[sys.executable,'-B','-m','research.p1_closeout.rehearsal','lifecycle-worker','--run',str(run),'--detach']
    launcher=subprocess.run(command,cwd=contract.ROOT,capture_output=True,text=True,check=True)
    def wait_until(predicate,seconds=30):
        deadline=time.monotonic()+seconds
        while time.monotonic()<deadline:
            if predicate():return
            time.sleep(.1)
        raise AssertionError('lifecycle condition did not occur within bounded wait')
    wait_until(lambda:common.owner_alive(run))
    owner=common.read_json(run/'owner.json')
    wait_until(lambda:(run/'heartbeat.json').exists() and common.read_json(run/'heartbeat.json').get('episodes_done',0)>=3)
    # The launcher has exited. Closing independent observer and CPU processes must retain this owner.
    subprocess.run([sys.executable,'-B','-c','print(sum(range(100000)))'],capture_output=True,check=True)
    subprocess.run([sys.executable,'-B','-m','research.p1_closeout.monitor','--run',str(run),'--once'],capture_output=True,check=True)
    assert common.read_json(run/'owner.json')==owner
    duplicate=subprocess.run(command,cwd=contract.ROOT,capture_output=True,text=True)
    assert duplicate.returncode and 'live owner' in duplicate.stderr
    requested=time.perf_counter();cycle_control.request_pause(run,note='isolated lifecycle pause')
    wait_until(lambda:not common.owner_alive(run))
    pause_s=time.perf_counter()-requested
    assert (run/'PAUSE_REQUEST.json').exists()
    committed=len(list((run/'units/cpu').glob('*.json')))
    cycle_control.resume(run,note='isolated lifecycle resume')
    subprocess.run(command,cwd=contract.ROOT,capture_output=True,text=True,check=True)
    wait_until(lambda:(run/'RESULT.json').exists())
    wait_until(lambda:not common.owner_alive(run))
    result=common.read_json(run/'RESULT.json')
    assert [r['index'] for r in result['units']]==list(range(80))
    assert len(list((run/'units/cpu').glob('*.json')))==80
    common.write_json(run/'LIFECYCLE_CHECK.json',{'status':'PASS','detached_launcher_exited':True,
        'same_owner_survived_independent_cpu_and_observer_exit':True,'duplicate_launch_refused':True,
        'pause_response_seconds':pause_s,'committed_before_pause':committed,'final_unique_units':80,
        'scope':'actual Windows WMI lifecycle with CPU development work; not formal GPU campaign shutdown testing',
        'source_identity':contract.source_identity()})
    print('P1 Windows detached lifecycle PASS',flush=True)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=['real','lifecycle-worker','lifecycle-check'])
    parser.add_argument('--run',default=str(DEFAULT));parser.add_argument('--detach',action='store_true')
    args=parser.parse_args(argv)
    if args.detach:
        common.detach_entry('research.p1_closeout.rehearsal',list(sys.argv[1:] if argv is None else argv),args.run);return 0
    if args.command=='real':real(args.run)
    elif args.command=='lifecycle-check':lifecycle_check(args.run)
    else:lifecycle_worker(args.run)
    return 0


if __name__=='__main__':raise SystemExit(main())
