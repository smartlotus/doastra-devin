"""Independent manual G1 baseline cycle; preparation never launches experiments."""
import argparse
import copy
import json
from pathlib import Path
import subprocess
import sys
import time

from research.skill_recovery import common, cycle_control
from . import contract
from .runtime import progress

ROOT=contract.ROOT
PLAN=ROOT/'plans/20261009_g1_generative'
CONFIG=PLAN/'CONTRACT.json'
RUN=ROOT/'runs/g1_generative_20261009'


def sources():
    names=['research/p1_closeout/'+name for name in ('generative_phase.py','pipeline.py','runtime.py',
            'long_term.py','training.py','data.py','model.py','evaluation.py','contract.py')]
    names+=['research/skill_recovery/'+name for name in ('common.py','teacher_feature_bridge.py','rollout.py','cycle_control.py')]
    names+=['research/fte_followup/recovery_validation.py','research/fte_followup/e2.py']
    names+=['research/deployment_efficiency/'+name for name in ('execution.py','g05_teacher_cache.py','g05_contract.py','g05_train.py','g05_probe.py')]
    names+=['src/spatial/'+name for name in ('backend.py','core.py','runtime.py')]
    names+=['scripts/'+name for name in ('run.ps1','fte_detach.ps1','fte_detached_worker.ps1')]
    if (ROOT/'research/followup_suite/resources.py').exists():names+=['research/followup_suite/resources.py']
    return {p:common.sha256_file(ROOT/p) for p in names}


def prepare():
    if (RUN/'PIPELINE_STATE.json').exists():raise ValueError('G1 already launched; prepared recipe cannot be replaced')
    old=contract.read(contract.PLAN/'CONTRACT.json')
    p1=contract.read(contract.RUN/'PIPELINE_STATE.json')
    if p1['status']!='COMPLETE' or p1['include_long_term'] is not False:
        raise ValueError('this G1 entry requires completed P1-only reference cycle')
    cfg=copy.deepcopy(old)
    cube=ROOT/'extensions/manipulation_lab'
    cfg['inputs']={p:h for p,h in old['inputs'].items() if not Path(p).resolve().is_relative_to(cube)}
    for p,h in cfg['inputs'].items():
        if common.sha256_file(p)!=h:raise ValueError('reference input drift: '+p)
    cfg.pop('seed_audit',None);cfg.pop('long_term_seed_audits',None)
    cfg.update(schema='g1-generative-baseline-contract-v1',phase='G1_GENERATIVE_BASELINE_ONLY',
        run=str(RUN),execution_enabled_by_preparation=False,source_p1_digest=old['digest'],
        source_p1_completed_utc=p1['completed_utc'],runtime_sources=sources())
    cfg['g1']={'steps':[f'{kind}_{seed}' for seed in (6101,6102) for kind in ('train','evaluate')],
        'new_trainings':2,'updates_per_training':3000,'effective_batch':64,'components':4,
        'loss':'conditional diagonal-Gaussian mixture negative log likelihood',
        'sample':'one categorical component and diagonal Gaussian draw per six-action plan; fixed inference seeds',
        'checkpoint_selection':'fixed 3000-update endpoint; no evaluation-dependent choice',
        'evaluation_seed_base':20271501,'states':20,'max_probe':500,'total_evaluation_episodes':80,
        'reference':'matching retained FTE seed; P1 checkpoints remain read-only',
        'train_cap_hours':2.,'evaluation_cap_hours':4.,'total_stage_cap_hours':12.,
        'continuation':'stop after G1 report; no mechanism, weighting, CubePlace or P1 rerun',
        'scientific_scope':'two-model recipe comparison on home development states; not independent method confirmation'}
    audit=contract.seed_audit(20271501,500,ignore_paths=(PLAN,RUN,ROOT/'plans/20261009_followup_suite'))
    cfg['digest']=contract.digest({k:v for k,v in cfg.items() if k!='digest'})
    common.write_json(CONFIG,cfg)
    common.write_json(PLAN/'PREPARATION.json',{'status':'READY_FOR_USER_LAUNCH','formal_run_started':False,
        'config_digest':cfg['digest'],'input_files_verified':len(cfg['inputs']),
        'p1_not_rerun':True,'cubeplace_not_a_dependency':True,'seed_audit':audit,
        'created_utc':common.now_utc(),'real_g1_training_executed':False})
    return cfg


def validate(cfg):
    if contract.digest({k:v for k,v in cfg.items() if k!='digest'})!=cfg['digest']:
        raise ValueError('G1 contract drift')
    if cfg['phase']!='G1_GENERATIVE_BASELINE_ONLY' or cfg['g1']['new_trainings']!=2:
        raise ValueError('unexpected G1 scope')
    for p,h in cfg['inputs'].items():
        if common.sha256_file(p)!=h:raise ValueError('G1 input drift: '+p)
    if sources()!=cfg['runtime_sources']:raise ValueError('G1 runtime code drift; prepare before launch or use explicit repair after launch')


def steps(cfg,run):
    run=Path(run)
    return [(f'{kind}_{seed}',kind,seed,run/'long_term'/f'generative{"_eval" if kind=="evaluate" else ""}_{seed}')
            for seed in cfg['train_seeds'] for kind in ('train','evaluate')]


def stopped(run):return (Path(run)/'STOP').exists() or (ROOT/'STOP').exists()


def chain(cfg,run,note):
    run=Path(run);path=run/'PIPELINE_STATE.json'
    validate(cfg)
    if not path.exists():
        contract.seed_audit(cfg['long_term']['generative_eval_base'],500,ignore_paths=(PLAN,run,ROOT/'plans/20261009_followup_suite'))
    state=contract.read(path) if path.exists() else {'schema':'g1-chain-v1','status':'READY',
        'contract_digest':cfg['digest'],'phase':'G1_GENERATIVE_BASELINE_ONLY','stages':{},
        'user_authorization':note,'created_utc':common.now_utc()}
    if state['contract_digest']!=cfg['digest']:raise ValueError('run recipe identity drift')
    common.write_json(path,state)
    for name,kind,seed,target in steps(cfg,run):
        receipt=target/'RESULT.json';prior=state['stages'].get(name)
        if prior and prior['status']=='COMPLETE':
            if common.sha256_file(receipt)!=prior['sha256']:raise ValueError('G1 completed receipt drift')
            continue
        if stopped(run):state['status']='PAUSED';common.write_json(path,state);return state
        target.mkdir(parents=True,exist_ok=True);log=run/'logs'/f'{name}.log';log.parent.mkdir(exist_ok=True)
        args=[sys.executable,'-u','-B','-m','research.p1_closeout.pipeline','g1','stage',
              '--run',str(target),'--root-run',str(run),'--kind',kind,'--seed',str(seed),'--user-note',note]
        with log.open('a',encoding='utf-8') as output:
            output.write('\n'+common.now_utc()+' '+kind+' seed '+str(seed)+'\n');output.flush()
            child=subprocess.Popen(args,cwd=ROOT,stdout=output,stderr=subprocess.STDOUT)
            state.update(status='RUNNING',current_stage=name,current_run=str(target),child_pid=child.pid)
            state['stages'][name]={'status':'RUNNING','run':str(target),'log':str(log),'child_pid':child.pid}
            common.write_json(path,state)
            while child.poll() is None:
                progress(run,'G1 '+name,current_run=str(target),child_pid=child.pid,
                    stages_done=sum(r['status']=='COMPLETE' for r in state['stages'].values()),stages_planned=4)
                if stopped(run) and not (target/'STOP').exists():cycle_control.request_pause(target,note='G1 parent pause')
                time.sleep(1)
        status=('FAILED' if child.returncode else 'BUDGET_EXHAUSTED' if (target/'BUDGET_EXHAUSTED.json').exists()
                else 'PAUSED' if (target/'STOP').exists() or (target/'PAUSE_REQUEST.json').exists()
                else 'COMPLETE' if receipt.exists() else 'FAILED_MISSING_RECEIPT')
        record={'status':status,'run':str(target),'log':str(log),'returncode':child.returncode}
        if status=='COMPLETE':record['sha256']=common.sha256_file(receipt)
        state['stages'][name]=record;state['status']=status;common.write_json(path,state)
        if status!='COMPLETE':return state
    result=report(cfg,run)
    state.update(status='COMPLETE',completed_utc=common.now_utc(),report=str(run/'RESULT_REPORT.md'))
    common.write_json(path,state);common.write_json(run/'RESULT.json',result)
    return state


def report(cfg,run):
    from research.fte_followup.recovery_validation import paired_effect
    run=Path(run);comparisons={};state_lists=[]
    for seed in cfg['train_seeds']:
        target=run/'long_term'/f'generative_eval_{seed}';r=contract.read(target/'RESULT.json')
        if set(r['rows'])!={'fte','mixture'} or any(len(rows)!=20 for rows in r['rows'].values()):
            raise ValueError('G1 evaluation incomplete; no zero-filled results')
        fingerprint_sets=[]
        for name,rows in r['rows'].items():
            for row in rows:
                saved=common.episode_unit(target,'longterm',f'{name}|{row["reset_seed"]}')
                if not saved or saved[0]!=row or not row['valid']:raise ValueError('G1 trajectory mismatch')
            fingerprint_sets.append({row['reset_seed']:row['initial_state_sha256'] for row in rows})
        if fingerprint_sets[0]!=fingerprint_sets[1]:raise ValueError('G1 physical pairing drift')
        state_lists.append(fingerprint_sets[0])
        comparisons[str(seed)]={'summary':r['summary'],'paired':paired_effect(r['rows']['fte'],r['rows']['mixture'])}
    if state_lists[0]!=state_lists[1]:raise ValueError('training seeds do not share fixed initial states')
    signal=all(v['paired']['difference_pp']>0 for v in comparisons.values())
    result={'status':'COMPLETE','decision':'CONSISTENT_DEVELOPMENT_GAIN' if signal else 'NO_CONSISTENT_DEVELOPMENT_GAIN',
        'comparisons':comparisons,'total_episodes':80,'new_trainings':2,'contract_digest':cfg['digest'],
        'independent_confirmation':False,'novelty_established':False,'next_experiment_launched':False}
    lines=['# G1 compact generative baseline: fixed-cycle result','','Two additional head trainings and 80 paired home development episodes. No P1 experiment was rerun.',
        '', '| Training seed | FTE successes / 20 | Mixture successes / 20 | Difference (pp) | Paired 95% interval (pp) |','|---|---:|---:|---:|---:|']
    for seed,v in comparisons.items():
        p=v['paired'];lines.append(f'| {seed} | {v["summary"]["fte"]["successes"]}/20 | {v["summary"]["mixture"]["successes"]}/20 | {p["difference_pp"]:+.1f} | {p["paired_bootstrap_95_percent_interval_pp"]} |')
    lines+=['', '## Interpretation','',result['decision']+'. These are two fixed trained models and 20 home states, not broad generalization or an independent method confirmation.',
        'Differences involve the output distribution, loss, parameter count and sampling. They do not identify multimodality as the unique mechanism.',
        'Behavior-stage breakdowns and all committed trajectories remain in per-seed RESULT.json and units/longterm. Improved scores require behavioral explanation before a larger evaluation.',
        '', '## Next budget decision','', 'Stop after this report. Equal-amplitude structured-error mechanism work is the next plan item, and needs its own fixed scope and explicit manual launch. Negative or unresolved results are retained; no seeds, sample size or budget are increased automatically.']
    (run/'RESULT_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return result


def resume(run,cfg,note):
    path=Path(run)/'PIPELINE_STATE.json'
    if not path.exists():raise ValueError('G1 resume requires an existing run; use Launch for a new cycle')
    validate(cfg);state=contract.read(path)
    if state['contract_digest']!=cfg['digest']:raise ValueError('G1 frozen run contract differs')
    if state['status']=='COMPLETE':raise ValueError('G1 complete; no repeated run')
    if common.owner_alive(run):raise ValueError('G1 owner is still alive')
    for _,_,_,target in steps(cfg,run):
        if common.owner_alive(target):raise ValueError('G1 stage owner is still alive')
    from .pipeline import resume_target
    for record in state['stages'].values():resume_target(record['run'],note)
    if (Path(run)/'STOP').exists() or (Path(run)/'PAUSE_REQUEST.json').exists():cycle_control.resume(run,note=note)
    return state


def main(argv=None):
    values=list(sys.argv[1:] if argv is None else argv)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','launch','resume','pause','status','monitor','run','stage'])
    parser.add_argument('--run',default=str(RUN));parser.add_argument('--root-run',default=str(RUN))
    parser.add_argument('--kind',choices=['train','evaluate']);parser.add_argument('--seed',type=int)
    parser.add_argument('--user-note');parser.add_argument('--detach',action='store_true');parser.add_argument('--once',action='store_true')
    args=parser.parse_args(values);run=Path(args.run).resolve();run.relative_to(ROOT)
    if args.command=='prepare':print(json.dumps({'status':'READY_FOR_USER_LAUNCH','digest':prepare()['digest']}));return 0
    if args.command=='status':
        state=contract.read(run/'PIPELINE_STATE.json') if (run/'PIPELINE_STATE.json').exists() else {'status':'PREPARED_NOT_LAUNCHED','phase':'G1_GENERATIVE_BASELINE_ONLY'}
        print(json.dumps(dict(state,owner_alive=common.owner_alive(run)),ensure_ascii=False));return 0
    if args.command=='monitor':
        from . import monitor
        original=monitor.snapshot
        monitor.snapshot=lambda path:original(path).replace('P1 research and paper closeout','G1 compact generative baseline')
        return monitor.main(['--run',str(run)]+(['--once'] if args.once else []))
    cfg=contract.read(CONFIG)
    if args.command=='pause':print(json.dumps(cycle_control.request_pause(run,note='User G1 pause',stage='G1')));return 0
    if not args.user_note:raise ValueError('manual user launch/continuation required')
    if args.command in ('launch','resume','run'):
        if str(run)!=cfg['run']:raise ValueError('G1 entry is bound to its exact run')
        if args.command=='launch' and (run/'PIPELINE_STATE.json').exists():raise ValueError('G1 already exists; use Resume')
        validate(cfg)
        if args.command=='resume':resume(run,cfg,args.user_note)
        if args.detach:
            actual=['g1','run',*values[1:]]
            common.detach_entry('research.p1_closeout.pipeline',actual,run);return 0
        with common.worker_session(run,stage='G1 baseline chain'):chain(cfg,run,args.user_note)
        return 0
    if args.command=='stage':
        root_run=Path(args.root_run).resolve()
        if str(root_run)!=cfg['run']:raise ValueError('wrong G1 root run')
        validate(cfg)
        if args.seed not in cfg['train_seeds'] or not args.kind:raise ValueError('fixed G1 stage and seed required')
        expected=dict((f'{kind}_{seed}',target) for _,kind,seed,target in steps(cfg,root_run))[f'{args.kind}_{args.seed}']
        if run!=expected:raise ValueError('G1 stage target differs from the frozen run')
        from . import long_term
        if (ROOT/'research/followup_suite/resources.py').exists():
            from research.followup_suite.resources import wait_for_lab
            from .runtime import Paused
            try:wait_for_lab(run)
            except Paused:return 0
        with common.worker_session(run,stage='G1 '+args.kind,device='cuda'):
            long_term.execute('generative' if args.kind=='train' else 'generative-eval',cfg,root_run,run,args.seed)
        return 0
    raise ValueError('unsupported G1 operation')
