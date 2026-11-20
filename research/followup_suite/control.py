"""Reuse existing single-owner workers for G2/G3/G4 and the manually authorized chain."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import sys
import time
from research.skill_recovery import common,cycle_control
from research.p1_closeout import contract, generative_phase as g1
from research.p1_closeout.runtime import progress,Paused
from . import config,mechanism,weighting,cube
from .resources import wait_for_lab

ROOT=config.ROOT
TERMINAL={'COMPLETE','CONDITION_NOT_MET','BASELINE_NOT_QUALIFIED','INDEPENDENT_NOT_CONFIRMED'}


@contextmanager
def gpu_session(run,label):
    wait_for_lab(run)
    with common.worker_session(run,stage=label,device='cuda'):yield


def stage_process(cfg,parent,name,kind,target,note,*,seed=None,arm=None,external=False):
    parent=Path(parent);target=Path(target);state_path=parent/'PIPELINE_STATE.json'
    state=common.read_json(state_path);previous=state['stages'].get(name);receipt=target/'RESULT.json'
    if previous and previous['status']=='COMPLETE':
        if common.sha256_file(receipt)!=previous['sha256']:raise ValueError('completed stage receipt drift')
        return True
    if (external or kind=='phase') and (target/'PIPELINE_STATE.json').exists():
        saved=common.read_json(target/'PIPELINE_STATE.json')
        if saved['status']=='COMPLETE':
            if not external and saved['contract_digest']!=cfg['digest']:raise ValueError('completed phase contract differs')
            for record in saved['stages'].values():
                if common.sha256_file(Path(record['run'])/'RESULT.json')!=record['sha256']:raise ValueError('completed G1 evidence drift')
            state['stages'][name]={'status':'COMPLETE','run':str(target),'sha256':common.sha256_file(receipt),'reused_without_worker':True}
            common.write_json(state_path,state);return True
    if (parent/'STOP').exists() or (ROOT/'STOP').exists():state['status']='PAUSED';common.write_json(state_path,state);return False
    target.mkdir(parents=True,exist_ok=True);log=parent/'logs'/f'{name}.log';log.parent.mkdir(exist_ok=True)
    if external:
        args=[sys.executable,'-u','-B','-m','research.p1_closeout.pipeline','g1','run','--run',str(target),'--user-note',note]
    else:
        args=[sys.executable,'-u','-B','-m','research.p1_closeout.pipeline','followup','stage','--phase',state['phase'],
              '--kind',kind,'--run',str(target),'--root-run',str(parent),'--user-note',note]
        if seed is not None:args+=['--seed',str(seed)]
        if arm:args+=['--arm',arm]
    with log.open('a',encoding='utf-8') as handle:
        child=subprocess.Popen(args,cwd=ROOT,stdout=handle,stderr=subprocess.STDOUT)
        state.update(status='RUNNING',current_stage=name,current_run=str(target),child_pid=child.pid)
        state['stages'][name]={'status':'RUNNING','run':str(target),'log':str(log)};common.write_json(state_path,state)
        while child.poll() is None:
            progress(parent,name,current_run=str(target),child_pid=child.pid,stages_done=sum(r['status']=='COMPLETE' for r in state['stages'].values()))
            if ((parent/'STOP').exists() or (ROOT/'STOP').exists()) and not (target/'STOP').exists():cycle_control.request_pause(target,note='authorized parent-chain pause')
            time.sleep(1)
    outcome=('FAILED' if child.returncode else 'BUDGET_EXHAUSTED' if (target/'BUDGET_EXHAUSTED.json').exists()
             else 'PAUSED' if (target/'STOP').exists() or (target/'PAUSE_REQUEST.json').exists()
             else 'COMPLETE' if receipt.exists() and common.read_json(receipt)['status'] in TERMINAL else 'FAILED_MISSING_RECEIPT')
    record={'status':outcome,'run':str(target),'log':str(log),'returncode':child.returncode}
    if outcome=='COMPLETE':record['sha256']=common.sha256_file(receipt)
    state['stages'][name]=record;state['status']=outcome;common.write_json(state_path,state)
    return outcome=='COMPLETE'


def state_start(cfg,run,phase,note):
    run=Path(run);path=run/'PIPELINE_STATE.json'
    if path.exists():
        state=common.read_json(path)
        if state['contract_digest']!=cfg['digest'] or state['phase']!=phase:raise ValueError('phase identity drift')
    else:
        state={'schema':'followup-phase-v1','phase':phase,'contract_digest':cfg['digest'],'status':'READY',
               'stages':{},'user_authorization':note,'created_utc':common.now_utc()};common.write_json(path,state)
    return state


def close_state(run):
    path=Path(run)/'PIPELINE_STATE.json';state=common.read_json(path)
    state.update(status='COMPLETE',completed_utc=common.now_utc());common.write_json(path,state)


def run_phase(cfg,run,phase,note):
    run=Path(run);config.validate(cfg);state_start(cfg,run,phase,note)
    def stage(name,kind,target,**kw):return stage_process(cfg,run,name,kind,target,note,**kw)
    if phase=='g2':
        config.bind_upstream(run,[g1.RUN/'RESULT.json'])
        for seed in cfg['suite']['g2']['seeds']:
            if not stage(f'seed_{seed}','g2_eval',run/f'seed_{seed}',seed=seed):return
        mechanism.summarize_phase(cfg,run)
    elif phase=='g3':
        weights=weighting.admission(cfg,run)
        if weights is None:close_state(run);return
        for seed in cfg['suite']['g3']['seeds']:
            for arm in ('uniform','weighted'):
                if not stage(f'{arm}_{seed}','g3_train',run/f'{arm}_{seed}',seed=seed,arm=arm):return
        if not stage('evaluation','g3_eval',run/'evaluation'):return
        weighting.finish(cfg,run)
    elif phase=='g4':
        weights=cube.transfer_weights(cfg,run)
        if weights is None:
            cube.final_report(cfg,run,{'reason':'no consistent admitted PushT objective signal'},'CONDITION_NOT_MET');close_state(run);return
        if not stage('expert_mechanism','g4_expert',run/'expert_mechanism'):return
        result=common.read_json(run/'expert_mechanism/RESULT.json');cube.verify_result_units(run/'expert_mechanism',result)
        axis=config.evidence(config.RUNS['g2_mechanism']/'RESULT.json')['result']['gate']['sensitive_axis']
        native=cube.native_mechanism(cfg,result,axis)
        common.write_json(run/'NATIVE_MECHANISM.json',native)
        if not native['mechanism_replicated']:
            cube.final_report(cfg,run,native,'CONDITION_NOT_MET');close_state(run);return
        if not stage('data','g4_collect',run/'data'):return
        collected=common.read_json(run/'data/RESULT.json')
        if collected['status']!='COMPLETE':cube.final_report(cfg,run,collected,'BASELINE_NOT_QUALIFIED');close_state(run);return
        if not stage('cache','g4_cache',run/'cache'):return
        for seed in cfg['suite']['g4']['seeds']:
            if not stage(f'uniform_{seed}','g4_train',run/f'uniform_{seed}',seed=seed,arm='uniform'):return
        if not stage('calibration','g4_calibrate',run/'calibration'):return
        calibrated=common.read_json(run/'calibration/RESULT.json');cube.verify_result_units(run/'calibration',calibrated)
        if not cube.baseline_admitted(cfg,calibrated):cube.final_report(cfg,run,calibrated,'BASELINE_NOT_QUALIFIED');close_state(run);return
        for seed in cfg['suite']['g4']['seeds']:
            if not stage(f'weighted_{seed}','g4_train',run/f'weighted_{seed}',seed=seed,arm='weighted'):return
        if not stage('development','g4_develop',run/'development'):return
        development=common.read_json(run/'development/RESULT.json');cube.verify_result_units(run/'development',development)
        comparison=cube.compare(cfg,development);common.write_json(run/'DEVELOPMENT_DECISION.json',comparison)
        if not comparison['supported_at_two_fixed_seeds']:
            cube.final_report(cfg,run,comparison,'CONDITION_NOT_MET');close_state(run);return
        if not stage('confirmation','g4_confirm',run/'confirmation'):return
        confirmation=common.read_json(run/'confirmation/RESULT.json');cube.verify_result_units(run/'confirmation',confirmation)
        decision=cube.compare(cfg,confirmation,confirmation=True)
        cube.final_report(cfg,run,decision,'COMPLETE' if decision['supported_at_two_fixed_seeds'] else 'INDEPENDENT_NOT_CONFIRMED')
    else:raise ValueError('unknown phase')
    close_state(run)


def run_all(cfg,run,note):
    run=Path(run);state_start(cfg,run,'all',note)
    if not stage_process(cfg,run,'G1','external',g1.RUN,note,external=True):return
    from .config import evidence
    records={'G1':evidence(g1.RUN/'RESULT.json')}
    for phase,name in [('g2','g2_mechanism'),('g3','g3_weighting'),('g4','g4_cube_transfer')]:
        target=config.RUNS[name]
        if not stage_process(cfg,run,phase,'phase',target,note,arm=phase):return
        records[phase]=evidence(target/'RESULT.json')
    common.write_json(run/'RESULT.json',{'status':'COMPLETE','phase_results':records,'no_robot_or_rl_executed':True,'novelty_established':False})
    (run/'RESULT_REPORT.md').write_text('# Prepared follow-up research cycle\n\n'+
        '\n'.join(name+': '+r['result']['status'] for name,r in records.items())+
        '\n\nQualification and mechanism conditions close unsupported branches. This cycle report is not a guarantee of method effectiveness or publication novelty.\n',encoding='utf-8')
    close_state(run)


def stage_target(root_run,kind,seed,arm):
    root_run=Path(root_run).resolve()
    if kind=='phase':
        if root_run!=config.RUNS['followup_all'] or arm not in ('g2','g3','g4'):raise ValueError('unregistered parent/phase')
        return config.RUNS[{'g2':'g2_mechanism','g3':'g3_weighting','g4':'g4_cube_transfer'}[arm]]
    if kind=='g2_eval':
        if root_run!=config.RUNS['g2_mechanism'] or seed not in (6101,6102):raise ValueError('unregistered mechanism seed/run')
        return root_run/f'seed_{seed}'
    if kind in ('g3_train','g4_train'):
        phase='g3_weighting' if kind=='g3_train' else 'g4_cube_transfer'
        seeds=(6101,6102) if kind=='g3_train' else (889501,889502)
        if root_run!=config.RUNS[phase] or seed not in seeds or arm not in ('uniform','weighted'):raise ValueError('unregistered training arm/seed')
        return root_run/f'{arm}_{seed}'
    fixed={'g3_eval':('g3_weighting','evaluation'),'g4_expert':('g4_cube_transfer','expert_mechanism'),
           'g4_collect':('g4_cube_transfer','data'),'g4_cache':('g4_cube_transfer','cache'),
           'g4_calibrate':('g4_cube_transfer','calibration'),'g4_develop':('g4_cube_transfer','development'),
           'g4_confirm':('g4_cube_transfer','confirmation')}
    if kind not in fixed or root_run!=config.RUNS[fixed[kind][0]]:raise ValueError('unregistered stage')
    return root_run/fixed[kind][1]


def stage(cfg,run,root_run,kind,seed,arm,note):
    config.validate(cfg);run=Path(run);root_run=Path(root_run)
    if run.resolve()!=stage_target(root_run,kind,seed,arm):raise ValueError('stage target differs from frozen identity')
    if kind=='phase':
        with common.worker_session(run,stage='followup '+arm):run_phase(cfg,run,arm,note)
        return
    with gpu_session(run,kind):
        if kind=='g2_eval':mechanism.evaluate(cfg,run,seed)
        elif kind=='g3_train':weighting.train(cfg,run,seed,arm,weighting.admission(cfg,root_run))
        elif kind=='g3_eval':weighting.evaluate(cfg,root_run,run)
        elif kind=='g4_expert':cube.evaluate(cfg,root_run,run,{name:None for name in cfg['suite']['g4']['expert_structures']},expert=True)
        elif kind=='g4_collect':cube.collect(cfg,run)
        elif kind=='g4_cache':cube.cache(cfg,root_run,run)
        elif kind=='g4_train':cube.train(cfg,root_run,run,seed,(1.,1.,1.,1.) if arm=='uniform' else cube.transfer_weights(cfg,root_run))
        elif kind in ('g4_calibrate','g4_develop','g4_confirm'):
            models={f'{a}_{s}':root_run/f'{a}_{s}' for s in cfg['suite']['g4']['seeds'] for a in ('uniform',) if kind=='g4_calibrate'}
            if kind!='g4_calibrate':models={f'{a}_{s}':root_run/f'{a}_{s}' for s in cfg['suite']['g4']['seeds'] for a in ('uniform','weighted')}
            cube.evaluate(cfg,root_run,run,models,confirmation=kind=='g4_confirm')
        else:raise ValueError('unknown stage kind')


def resume(run,cfg):
    path=Path(run)/'PIPELINE_STATE.json'
    if not path.exists():raise ValueError('resume cannot create a new run')
    state=common.read_json(path)
    if common.owner_alive(run) or state['status']=='COMPLETE':raise ValueError('live/completed run cannot be resumed')
    if state['contract_digest']!=cfg['digest']:raise ValueError('frozen suite contract differs')
    from research.p1_closeout.pipeline import resume_target
    for record in state['stages'].values():
        if common.owner_alive(record['run']):raise ValueError('child owner still alive')
        resume_target(record['run'],'User manually resumed the exact followup run')
        child_state=Path(record['run'])/'PIPELINE_STATE.json'
        if child_state.exists() and common.read_json(child_state)['status']!='COMPLETE':
            if Path(record['run'])==g1.RUN:g1.resume(record['run'],contract.read(g1.CONFIG),'full-chain resume')
            else:resume(record['run'],cfg)
    if (Path(run)/'STOP').exists() or (Path(run)/'PAUSE_REQUEST.json').exists():cycle_control.resume(run,note='manual suite resume')


def main(argv=None):
    values=list(sys.argv[1:] if argv is None else argv);p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['prepare','launch','resume','pause','status','monitor','run','stage'])
    p.add_argument('--phase',choices=['all','g2','g3','g4'],default='all');p.add_argument('--run');p.add_argument('--root-run')
    p.add_argument('--kind');p.add_argument('--seed',type=int);p.add_argument('--arm');p.add_argument('--user-note');p.add_argument('--detach',action='store_true');p.add_argument('--once',action='store_true')
    args=p.parse_args(values);names={'all':'followup_all','g2':'g2_mechanism','g3':'g3_weighting','g4':'g4_cube_transfer'}
    run=Path(args.run or config.RUNS[names[args.phase]]).resolve();run.relative_to(ROOT)
    if args.command=='prepare':print(json.dumps({'status':'PREPARED_NOT_LAUNCHED','digest':config.prepare()['digest']}));return 0
    if args.command=='status':
        state=common.read_json(run/'PIPELINE_STATE.json') if (run/'PIPELINE_STATE.json').exists() else {'status':'PREPARED_NOT_LAUNCHED','phase':args.phase}
        print(json.dumps(dict(state,owner_alive=common.owner_alive(run)),ensure_ascii=False));return 0
    if args.command=='monitor':
        from research.p1_closeout import monitor
        original=monitor.snapshot;monitor.snapshot=lambda path:original(path).replace('P1 research and paper closeout','Prepared follow-up research '+args.phase)
        return monitor.main(['--run',str(run)]+(['--once'] if args.once else []))
    cfg=config.load();config.validate(cfg)
    if args.command=='pause':print(json.dumps(cycle_control.request_pause(run,note='User requested exact followup pause')));return 0
    if not args.user_note:raise ValueError('manual user launch authorization required')
    if args.command=='stage':
        try:stage(cfg,run,args.root_run,args.kind,args.seed,args.arm,args.user_note)
        except Paused:pass
        return 0
    if run!=config.RUNS[names[args.phase]]:raise ValueError('operation is bound to the exact registered phase run')
    if args.command=='launch' and (run/'PIPELINE_STATE.json').exists():raise ValueError('run exists; use Resume, do not reset it')
    if args.command=='launch' and args.phase=='all':
        if common.owner_alive(g1.RUN) or any(common.owner_alive(config.RUNS[name]) for name in ('g2_mechanism','g3_weighting','g4_cube_transfer')):
            raise ValueError('a standalone research phase is already running; monitor it and wait, no duplicate launch')
    if args.phase=='g2':config.evidence(g1.RUN/'RESULT.json')
    if args.phase=='g3':config.evidence(config.RUNS['g2_mechanism']/'RESULT.json')
    if args.phase=='g4':config.evidence(config.RUNS['g3_weighting']/'RESULT.json')
    if args.command=='resume':resume(run,cfg)
    if args.detach:
        actual=['followup','run',*values[1:]]
        if '--run' not in actual:actual+=['--run',str(run)]
        common.detach_entry('research.p1_closeout.pipeline',actual,run);return 0
    with common.worker_session(run,stage='followup '+args.phase):
        if args.phase=='all':run_all(cfg,run,args.user_note)
        else:run_phase(cfg,run,args.phase,args.user_note)
    return 0
