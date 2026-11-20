"""Prepare, dispatch, pause, resume and observe the fixed research/paper chain."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from research.skill_recovery import common, cycle_control
from research.p1_closeout import contract
from research.p1_closeout.runtime import Paused, progress


def stages(cfg, run, include_long_term=True):
    run = Path(run)
    items = []
    for arm in cfg['arms']:
        for seed in cfg['train_seeds']:
            name = f'{arm}_{seed}'
            items.append((name, 'train', run / 'training' / name, ['--arm',arm,'--seed',str(seed)]))
    items.append(('hold_diagnostic','evaluate',run/'diagnostic/hold',['--model','hold','--diagnostic']))
    from .evaluation import model_names
    for name in model_names(): items.append(('final_'+name,'evaluate',run/'evaluation'/name,['--model',name]))
    for name in model_names(): items.append(('cost_'+name,'cost',run/'cost'/name,['--model',name]))
    items.append(('paper','paper',run/'paper_build',[]))
    if include_long_term:
        for seed in cfg['train_seeds']:
            items.append((f'generative_{seed}','generative',run/'long_term'/f'generative_{seed}',['--seed',str(seed)]))
            items.append((f'generative_eval_{seed}','generative-eval',run/'long_term'/f'generative_eval_{seed}',['--seed',str(seed)]))
        items.append(('mechanism','mechanism',run/'long_term/mechanism',[]))
        items.append(('sensitive_method','sensitive-method',run/'long_term/sensitive_method',[]))
        items.append(('second_task','second-task',run/'long_term/second_task',[]))
    return items


def chain(cfg, run, note, *, include_long_term=True):
    run = Path(run)
    state_path = run / 'PIPELINE_STATE.json'
    state = contract.read(state_path) if state_path.exists() else {
        'schema':'p1-chain-v1','contract_digest':cfg['digest'], 'sources':contract.source_identity(),
        'include_long_term':include_long_term, 'user_authorization':note, 'stages':{}, 'created_utc':common.now_utc()}
    if state['include_long_term'] != include_long_term: raise ValueError('frozen chain scope changed')
    contract.validate(cfg, sources=state['sources'], run=run)
    if not state['stages']:
        contract.seed_audit(cfg['evaluation']['base_seed'], cfg['evaluation']['probe_span'])
        if include_long_term:
            for audit in cfg['long_term_seed_audits']:contract.seed_audit(audit['base'],audit['span'])
    common.write_json(state_path,state)
    for name,command,target,extra in stages(cfg,run,include_long_term):
        previous = state['stages'].get(name)
        receipt = target / 'RESULT.json'
        if previous and previous['status']=='COMPLETE':
            if common.sha256_file(receipt) != previous['sha256']: raise ValueError('stage receipt drift: '+name)
            continue
        if (run/'STOP').exists() or (ROOT/'STOP').exists():
            state['status']='PAUSED';common.write_json(state_path,state);return state
        target.mkdir(parents=True,exist_ok=True)
        log = run/'logs'/f'{name}.log'; log.parent.mkdir(exist_ok=True)
        args = [sys.executable,'-u','-B','-m','research.p1_closeout.pipeline',command,
                '--run',str(target),'--root-run',str(run),'--user-note',note,*extra]
        with log.open('a',encoding='utf-8') as output:
            child = subprocess.Popen(args,cwd=ROOT,stdout=output,stderr=subprocess.STDOUT)
            state.update(status='RUNNING',current_stage=name,current_run=str(target),child_pid=child.pid,
                         stage_started_unix=time.time())
            state['stages'][name]={'status':'RUNNING','run':str(target),'log':str(log)}
            common.write_json(state_path,state)
            while child.poll() is None:
                progress(run,name,current_run=str(target),child_pid=child.pid,
                         stages_done=sum(r['status']=='COMPLETE' for r in state['stages'].values()),
                         stages_planned=len(stages(cfg,run,include_long_term)))
                if (run/'STOP').exists() or (ROOT/'STOP').exists():
                    if not (target/'STOP').exists(): cycle_control.request_pause(target,note='parent P1 chain pause')
                time.sleep(1)
        if child.returncode: status='FAILED'
        elif (target/'BUDGET_EXHAUSTED.json').exists(): status='BUDGET_EXHAUSTED'
        elif (target/'STOP').exists() or (target/'PAUSE_REQUEST.json').exists(): status='PAUSED'
        elif receipt.exists(): status='COMPLETE'
        else: status='FAILED_MISSING_RECEIPT'
        record={'status':status,'run':str(target),'log':str(log),'returncode':child.returncode,
                'stage_wall_seconds':time.time()-state['stage_started_unix']}
        if status=='COMPLETE': record['sha256']=common.sha256_file(receipt)
        state['stages'][name]=record;state['status']=status;common.write_json(state_path,state)
        if status != 'COMPLETE':return state
    state.update(status='COMPLETE',completed_utc=common.now_utc())
    common.write_json(state_path,state)
    common.write_json(run/'RESULT.json',{'status':'COMPLETE','stages':state['stages'],
        'p1_paper':str(contract.PAPER/'manuscript_en.md'),'long_term_is_not_novelty_confirmation':True})
    if include_long_term:
        from .long_term import report
        report(cfg,run)
    return state


def control(command, run, note):
    run=Path(run).resolve();run.relative_to(ROOT)
    path=run/'PIPELINE_STATE.json'
    if command=='pause':
        return cycle_control.request_pause(run,note=note,stage='p1-closeout')
    if command=='status':
        state=contract.read(path) if path.exists() else {'status':'PREPARED_NOT_LAUNCHED','run':str(run)}
        if state.get('current_run'):
            state=dict(state,child=cycle_control.pause_state(state['current_run']))
        return dict(state,owner_alive=common.owner_alive(run))
    if command=='resume':
        if not path.exists(): raise ValueError('resume requires this exact existing run')
        if common.owner_alive(run):raise ValueError('root owner still alive')
        state=contract.read(path)
        contract.validate(contract.read(contract.PLAN/'CONTRACT.json'),sources=state['sources'],run=run)
        if state['status']=='COMPLETE':raise ValueError('completed run cannot be resumed')
        for record in state['stages'].values():
            target=Path(record['run'])
            if common.owner_alive(target):raise ValueError('stage owner still alive')
            if (target/'BUDGET_EXHAUSTED.json').exists():raise ValueError('budget exhausted; resume does not enlarge it')
            resume_target(target,note)
        if (run/'STOP').exists() or (run/'PAUSE_REQUEST.json').exists():cycle_control.resume(run,note=note)
        return state


def resume_target(target,note):
    target=Path(target)
    if common.owner_alive(target):raise ValueError('nested stage owner still alive')
    if (target/'BUDGET_EXHAUSTED.json').exists():raise ValueError('nested budget exhausted; no implicit extension')
    pause=target/'PAUSE_REQUEST.json'
    if pause.exists():
        child=contract.read(pause).get('child_run')
        if child:
            child=Path(child).resolve();child.relative_to(target.resolve())
            resume_target(child,note)
    if (target/'STOP').exists() or pause.exists():cycle_control.resume(target,note=note)


def main(argv=None):
    routed=list(sys.argv[1:] if argv is None else argv)
    if routed and routed[0]=='privileged-native-cut':
        from research.privileged_native_cut.control import main as privileged_cut_main
        return privileged_cut_main(routed[1:])
    if routed and routed[0]=='control-transfer-teacher':
        from research.control_transfer_teacher.control import main as transfer_teacher_main
        return transfer_teacher_main(routed[1:])
    if routed and routed[0]=='control-induced-transfer':
        from research.control_induced_transfer.control import main as conditional_transfer_main
        return conditional_transfer_main(routed[1:])
    if routed and routed[0]=='recovery-path-fit':
        from research.recovery_path_fit import main as recovery_fit_main
        return recovery_fit_main(routed[1:])
    if routed and routed[0]=='prospective-pair-native':
        if len(routed)!=1:raise ValueError('known-case native qualification takes no experimental arguments')
        from research.prospective_pair.native import main as prospective_native_main
        return prospective_native_main()
    if routed and routed[0]=='paired-state-penalty':
        from research.paired_state_penalty import main as paired_penalty_main
        return paired_penalty_main(routed[1:])
    if routed and routed[0]=='paired-state-probe':
        from research.paired_state_probe import main as paired_state_main
        return paired_state_main(routed[1:])
    if routed and routed[0]=='nonlinear-geometry':
        from research.nonlinear_geometry.control import main as nonlinear_main
        return nonlinear_main(routed[1:])
    routed=list(sys.argv[1:] if argv is None else argv)
    if routed and routed[0]=='g1-fte-reference':
        from research.g1_fte_reference.control import main as reference_main
        return reference_main(routed[1:])
    if routed and routed[0]=='g1-noise':
        from research.chunk_mixture.control import main as noise_main
        return noise_main(routed[1:])
    if routed and routed[0]=='g1-noise-rehearsal':
        if len(routed)!=1:raise ValueError('native rehearsal takes no experimental arguments')
        from research.chunk_mixture.rehearsal import main as noise_native_main
        return noise_native_main()
    if routed and routed[0]=='encoder-control':
        from research.paper_encoder_control.control import main as encoder_control_main
        return encoder_control_main(routed[1:])
    if routed and routed[0]=='g1-mixture-diagnosis':
        if len(routed)!=1:raise ValueError('saved diagnosis takes no experimental arguments')
        from research.chunk_mixture.diagnose_g1 import main as g1_diagnosis_main
        return g1_diagnosis_main()
    if routed and routed[0]=='chunk-mixture-math':
        if len(routed)!=1:raise ValueError('synthetic check takes no experimental arguments')
        from research.chunk_mixture.verify import main as mixture_math_main
        return mixture_math_main()
    if routed and routed[0]=='paired-effect':
        from research.paired_effect.control import main as paired_effect_main
        return paired_effect_main(routed[1:])
    if routed and routed[0]=='paired-action':
        from research.paired_action.control import main as paired_action_main
        return paired_action_main(routed[1:])
    if routed and routed[0]=='action-effect':
        from research.action_effect.control import main as action_effect_main
        return action_effect_main(routed[1:])
    if routed and routed[0]=='shared-cut':
        from research.shared_cut.control import main as shared_cut_main
        return shared_cut_main(routed[1:])
    if routed and routed[0]=='temporal-edit':
        from research.temporal_policy_edit.control import main as temporal_main
        return temporal_main(routed[1:])
    if routed and routed[0]=='local-edit-fresh':
        from research.local_policy_edit_fresh.control import main as fresh_main
        return fresh_main(routed[1:])
    if routed and routed[0]=='local-edit-next':
        from research.local_policy_edit_v2.control import main as next_edit_main
        return next_edit_main(routed[1:])
    if routed and routed[0]=='local-edit':
        from research.local_policy_edit.control import main as edit_main
        return edit_main(routed[1:])
    if routed and routed[0]=='robot-prior':
        from research.paper_robot_prior.control import main as prior_main
        return prior_main(routed[1:])
    if routed and routed[0]=='paper-sampler':
        from research.paper_sampler.control import main as sampler_main
        return sampler_main(routed[1:])
    if routed and routed[0]=='g1':
        from .generative_phase import main as g1_main
        return g1_main(routed[1:])
    if routed and routed[0]=='followup':
        from research.followup_suite.control import main as followup_main
        return followup_main(routed[1:])
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','launch','resume','pause','status','train','evaluate','cost','paper',
        'generative','generative-eval','mechanism','sensitive-method','second-task'])
    parser.add_argument('--run',default=str(contract.RUN));parser.add_argument('--root-run',default=str(contract.RUN))
    parser.add_argument('--user-note');parser.add_argument('--detach',action='store_true')
    parser.add_argument('--p1-only',action='store_true');parser.add_argument('--arm');parser.add_argument('--seed',type=int)
    parser.add_argument('--model');parser.add_argument('--diagnostic',action='store_true')
    args=parser.parse_args(argv)
    run=Path(args.run).resolve();run.relative_to(ROOT)
    if args.command=='prepare':
        cfg=contract.prepare()
        from .paper import build
        print(json.dumps(build(cfg),ensure_ascii=False));return 0
    if args.command in ('pause','status'):
        print(json.dumps(control(args.command,run,args.user_note),ensure_ascii=False,default=str));return 0
    if not args.user_note:raise ValueError('explicit launch instruction required; preparation grants no execution authorization')
    cfg=contract.read(contract.PLAN/'CONTRACT.json')
    if args.command in ('launch','resume'):
        if args.command=='launch' and (run/'PIPELINE_STATE.json').exists():
            raise ValueError('existing run: use the named resume entry; launch never overwrites it')
        if args.command=='resume':
            state=control('resume',run,args.user_note)
            args.p1_only=not state['include_long_term']
        if args.detach:
            actual=list(sys.argv[1:] if argv is None else argv)
            if args.command=='resume':
                # The child must not try to consume pause markers a second time.
                actual[0]='continue'
            return detached(actual,run)
        with common.worker_session(run,stage='p1-paper-chain'):
            result=chain(cfg,run,args.user_note,include_long_term=not args.p1_only)
            progress(run,'P1 chain terminal',chain_status=result['status'])
            print(json.dumps(result,ensure_ascii=False))
        return 0
    contract.validate(cfg, run=args.root_run)
    with common.worker_session(run,stage=args.command,device='cpu' if args.command=='paper' else 'cuda'):
        try:
            if args.command=='train':
                from .training import train
                train(cfg,run,args.arm,args.seed)
            elif args.command=='evaluate':
                from .evaluation import evaluate
                evaluate(cfg,args.root_run,run,args.model,diagnostic=args.diagnostic)
            elif args.command=='cost':
                from .cost import measure
                measure(cfg,args.root_run,run,args.model)
            elif args.command=='paper':
                from .evaluation import aggregate
                from .paper import build
                aggregate(cfg,args.root_run)
                result=build(cfg,args.root_run);common.write_json(run/'RESULT.json',result)
            else:
                from .long_term import execute
                execute(args.command,cfg,args.root_run,run,args.seed)
        except Paused:pass
    return 0


def detached(actual,run):
    # common.detach_entry delegates to the already verified WMI project launcher.
    common.detach_entry('research.p1_closeout.pipeline',actual,run)
    return 0


if __name__=='__main__':
    # continuation is internal to detached resume; retains the frozen scope.
    if len(sys.argv)>1 and sys.argv[1]=='continue':
        sys.argv[1]='launch'
        parser_run=Path(sys.argv[sys.argv.index('--run')+1])
        saved=contract.read(parser_run/'PIPELINE_STATE.json')
        note=sys.argv[sys.argv.index('--user-note')+1]
        with common.worker_session(parser_run,stage='p1-paper-chain'):
            chain(contract.read(contract.PLAN/'CONTRACT.json'),parser_run,note,include_long_term=saved['include_long_term'])
    else:
        raise SystemExit(main())
