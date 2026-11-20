"""Fixed short-assistance validation on new home states with a replan control."""
from __future__ import annotations
import argparse
import hashlib
import math
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT),str(ROOT/'src')]
from research.skill_recovery import common, rollout, teacher_feature_bridge as bridge
from research.fte_followup.e2 import AcceleratedTeacher, ShortRecovery, SCHEDULE

DEFAULT_RUN = ROOT/'runs/fte_recovery_validation_20261008'
ARMS = ('fte_baseline','student_replan_control','short_teacher_assistance')
MODEL_RUN = ROOT/'runs/fte_bridge_20261007'


class StudentReplan:
    def __init__(self,student):
        self.student=student
        self.calls=0
    def begin_episode(self,seed):
        self.calls=0
    def chunk(self,window):
        self.calls+=1
        return self.student.chunk(window)
    def synchronize(self):
        self.student.synchronize()


class InstrumentedRecovery(ShortRecovery):
    def __init__(self,student,helper,source):
        self.source=source
        super().__init__(student,helper)
    def chunk(self,window):
        started=time.perf_counter()
        served=np.asarray(super().chunk(window))
        self.synchronize()
        event=self.events[-1]
        event['intervention_admitted']=event['teacher_assistance']
        event['teacher_assistance']=event['intervention_admitted'] and self.source=='teacher_ddim25'
        event['intervention_source']=self.source
        event['intervention_count']=self.queries
        event['teacher_queries_used']=self.queries if self.source=='teacher_ddim25' else 0
        event['served_vs_student_l2_mean_mm']=float(np.linalg.norm(served-self.previous,axis=-1).mean()*1000)
        event['full_planning_wall_ms']=(time.perf_counter()-started)*1000
        return served


def physical_initial_state(backend):
    data=backend.env.data
    fields=('qpos','qvel','act','ctrl','mocap_pos','mocap_quat','qacc_warmstart')
    payload={name:np.asarray(getattr(data,name)).copy() for name in fields}
    payload['time']=np.asarray(data.time,dtype=np.float64)
    payload['target_body_position']=np.asarray(backend.env.model.body_pos[backend.env.sign_body]).copy()
    payload['wrapper_step']=np.asarray(backend.env.current_step,dtype=np.int64)
    hasher=hashlib.sha256()
    for name,value in sorted(payload.items()):
        hasher.update(name.encode())
        hasher.update(str(value.dtype).encode())
        hasher.update(repr(value.shape).encode())
        hasher.update(np.ascontiguousarray(value).tobytes())
    return hasher.hexdigest(),payload


class ResetGuard:
    def __init__(self,backend,expected):
        self.backend=backend
        self.expected=expected
        self.initial=None
        self.fingerprint=None
    def __getattr__(self,name):
        return getattr(self.backend,name)
    def reset(self,condition,seed):
        observation=self.backend.reset(condition,seed)
        self.fingerprint,self.initial=physical_initial_state(self.backend)
        if self.fingerprint!=self.expected:
            raise ValueError(f'initial simulator state drift for reset {seed}')
        return observation


def arm_order(index):
    offset=index%len(ARMS)
    return ARMS[offset:]+ARMS[:offset]


def exact_mcnemar(wins,losses):
    n=int(wins)+int(losses)
    if not n:
        return 1.
    return min(1.,2.*sum(math.comb(n,k) for k in range(min(wins,losses)+1))/2**n)


def paired_effect(reference,candidate,bootstrap_seed=7301):
    ref={row['reset_seed']:row for row in reference}
    cand={row['reset_seed']:row for row in candidate}
    if len(ref)!=len(reference) or len(cand)!=len(candidate) or set(ref)!=set(cand):
        raise ValueError('primary comparison requires unique identical paired reset keys')
    differences=[]
    for seed in sorted(ref):
        if not ref[seed]['valid'] or not cand[seed]['valid']:
            raise ValueError('invalid initial state cannot become a policy failure')
        differences.append(int(cand[seed]['success'])-int(ref[seed]['success']))
    diff=np.asarray(differences,dtype=np.float64)
    wins=int((diff>0).sum());losses=int((diff<0).sum())
    rng=np.random.default_rng(bootstrap_seed)
    draws=rng.choice(diff,size=(10000,len(diff)),replace=True).mean(axis=1)
    return {'pairs':len(diff),'candidate_only_wins':wins,'reference_only_wins':losses,
            'success_count_difference':int(diff.sum()),'difference_pp':float(diff.mean()*100),
            'exact_two_sided_mcnemar_p':exact_mcnemar(wins,losses),
            'paired_bootstrap_95_percent_interval_pp':(np.quantile(draws,[.025,.975])*100).tolist(),
            'bootstrap_seed':bootstrap_seed}


def analyze(rows,phase,count):
    if set(rows)!=set(ARMS) or any(len(value)!=count for value in rows.values()):
        raise ValueError('complete phase requires every fixed reset in every arm')
    summary=rollout.summarize_paired(rows)
    primary=paired_effect(rows['student_replan_control'],rows['short_teacher_assistance'])
    secondary=paired_effect(rows['fte_baseline'],rows['short_teacher_assistance'])
    signal=(primary['success_count_difference']>=4 and secondary['success_count_difference']>=4
            and primary['exact_two_sided_mcnemar_p']<=.05)
    costs={}
    for arm,value in rows.items():
        costs[arm]={'teacher_queries_total':sum(row['teacher_queries'] for row in value),
            'interventions_total':sum(row['interventions'] for row in value),
            'episode_wall_seconds_total':sum(row['wall_s'] for row in value),
            'generation_seconds_total':sum(row['generation_time_s'] for row in value),
            'max_episode_query_count':max(row['teacher_queries'] for row in value),
            'maximum_planning_latency_ms':max(row['planning_latency_ms_max'] for row in value)}
    if costs['short_teacher_assistance']['max_episode_query_count']>8:
        raise ValueError('teacher intervention quota exceeded')
    return {'schema':'short-recovery-validation-result-v1','status':'COMPLETE','phase':phase,
            'summary':summary,'primary_assistance_vs_replan':primary,'secondary_assistance_vs_baseline':secondary,
            'registered_signal_passed':signal,'costs':costs,'rows':rows,
            'interpretation':'home reset-state policy test; not an independent training cohort or proof of novelty'}


def freeze(run,backend,rehearsal=False):
    run=Path(run)
    checkpoint=bridge.selected_head_checkpoint(MODEL_RUN)
    candidates={'screen':{'base':20261901 if rehearsal else 20262001,'count':3 if rehearsal else 40,
                          'max_probe':60 if rehearsal else 400}}
    if not rehearsal:
        candidates['confirmation']={'base':20263001,'count':40,'max_probe':400}
    config={'schema':'short-recovery-validation-contract-v1','config_id':'SHORT-RECOVERY-VALIDATION-20261008-V1',
        'user_scope':'continue the recommended priority sequence; automatic launch authorized',
        'source_student':str(checkpoint),'source_student_sha256':common.sha256_file(checkpoint),
        'source_bridge_digest':common.read_json(MODEL_RUN/'BRIDGE_CONFIG.json')['config_digest'],
        'action_stats_sha256':common.sha256_file(MODEL_RUN/'ACTION_STATS.json'),
        'teacher_protocol_sha256':common.sha256_file(bridge.PROTOCOL_PATH),
        'teacher_schedule':common.read_json(SCHEDULE)['scheduler_override'],
        'module_sha256':common.sha256_file(__file__),'detector_module_sha256':common.sha256_file(ROOT/'research/fte_followup/e2.py'),
        'simulator_module_sha256':common.sha256_file(backend.paths['env_source']/'env_gym_ee.py'),
        'simulator_xml_sha256':common.sha256_file(backend.paths['xml']),
        'arms':list(ARMS),'arm_order':'rotate by fixed reset index; no output-dependent ordering',
        'phase_allocations':candidates,'active_phase_hours':.1 if rehearsal else 1.,
        'max_total_active_hours':.1 if rehearsal else 2.,'steps_max':24 if rehearsal else 1000,
        'trigger':{'max_lane_l2_change_m':.002,'consecutive_replans':3,'cooldown_replans':10,'interventions_max':8},
        'gate':{'additional_successes_vs_both_controls_min':4,'primary_exact_mcnemar_p_max':.05},
        'rehearsal_only':bool(rehearsal),'training_updates':0,
        'final_eval_window_unused':True,'created_before_any_policy_output':True}
    path=run/'VALIDATION_CONFIG.json'
    if path.exists():
        previous=common.read_json(path)
        if {k:v for k,v in previous.items() if k!='digest'}!=config:
            raise ValueError('frozen validation contract drift')
        return previous
    used=set()
    for phase,allocation in candidates.items():
        folder=run/phase
        folder.mkdir(parents=True,exist_ok=True)
        payload=rollout.materialize_dev_resets(backend,count=allocation['count'],condition=common.condition_for_cell('home'),
            base_seed=allocation['base'],max_probe=allocation['max_probe'])
        for index,entry in enumerate(payload['resets']):
            seed=entry['seed']
            if seed in used or 20261201<=seed<20261401 or 42000<=seed<48000:
                raise ValueError('reset overlaps training/old-development/final-evaluation windows')
            used.add(seed)
            backend.reset(common.condition_for_cell('home'),seed)
            entry['initial_state_sha256']=physical_initial_state(backend)[0]
            entry['arm_order']=list(arm_order(index))
        common.write_json(folder/'RESETS_MATERIALIZED.json',payload)
        config['phase_allocations'][phase]['resets_sha256']=common.sha256_file(folder/'RESETS_MATERIALIZED.json')
    config['digest']=bridge.digest(config)
    common.write_json(path,config)
    return config


def validate_loaded_contract(run,config):
    if bridge.digest({k:v for k,v in config.items() if k!='digest'})!=config['digest']:
        raise ValueError('validation config digest drift')
    inputs={'source_student':config['source_student_sha256'],str(MODEL_RUN/'ACTION_STATS.json'):config['action_stats_sha256'],
            str(bridge.PROTOCOL_PATH):config['teacher_protocol_sha256']}
    for path,expected in inputs.items():
        target=config['source_student'] if path=='source_student' else path
        if common.sha256_file(target)!=expected:
            raise ValueError('frozen model input drift')
    for phase,allocation in config['phase_allocations'].items():
        if common.sha256_file(Path(run)/phase/'RESETS_MATERIALIZED.json')!=allocation['resets_sha256']:
            raise ValueError('frozen initial-state list drift')


def execute_phase(run,phase,config,backend,servers,note):
    run=Path(run)
    payload=common.read_json(run/phase/'RESETS_MATERIALIZED.json')
    rows={arm:[] for arm in ARMS}
    budget=common.StageBudget(run,phase,config['active_phase_hours'],config['digest'],note,'short-recovery-'+phase)
    completed=0
    for index,entry in enumerate(payload['resets']):
        for arm in entry['arm_order']:
            key=f"{phase}|{arm}|home|{entry['seed']}"
            saved=common.episode_unit(run,'validation',key)
            if saved:
                rows[arm].append(saved[0]);completed+=1
                continue
            if budget.exhausted() or (run/'STOP').exists() or (ROOT/'STOP').exists():
                common.write_json(run/('BUDGET_EXHAUSTED.json' if budget.exhausted() else 'PAUSE_REQUEST.json'),
                                  {'phase':phase,'arm':arm,'reset_seed':entry['seed']})
                return None
            server=servers[arm]
            if hasattr(server,'begin_episode'):
                server.begin_episode(1000000+entry['seed'])
            guard=ResetGuard(backend,entry['initial_state_sha256'])
            latencies=[]
            def on_replan(event):
                if hasattr(server,'events') and server.events:
                    latencies.append(server.events[-1]['full_planning_wall_ms'])
                if event['step']%60==0:
                    common.write_json(run/'heartbeat.json',{'status':'RUNNING','stage':'short recovery '+phase,
                        'phase':phase,'arm':arm,'seed':entry['seed'],'episode_step':event['step'],
                        'episodes_done':completed,'episodes_planned':len(payload['resets'])*3,
                        'updated_utc':common.now_utc()})
            start=budget.clock()
            row,arrays=rollout.trajectory(guard,server,condition=common.condition_for_cell('home'),reset_seed=entry['seed'],
                inference_seed=1000000+entry['seed'],mode='h6',max_steps=config['steps_max'],horizon=6,executed_length=6,
                record_images=index<3,on_replan=on_replan)
            budget.charge(f'{phase}:{arm}:{entry["seed"]}',budget.clock()-start)
            row['arm']=arm
            row['initial_state_sha256']=guard.fingerprint
            row['interventions']=server.queries if isinstance(server,InstrumentedRecovery) else 0
            row['teacher_queries']=row['interventions'] if arm=='short_teacher_assistance' else 0
            row['assistance_events']=list(server.events) if isinstance(server,InstrumentedRecovery) else []
            if latencies:
                row['planning_latency_ms_p50']=float(np.quantile(latencies,.5))
                row['planning_latency_ms_max']=float(max(latencies))
            else:
                # Baseline trajectory's existing per-chunk p95 is retained;
                # get its own latencies through a simple timed wrapper below.
                row['planning_latency_ms_p50']=float(server.latencies_p50)
                row['planning_latency_ms_max']=float(server.latencies_max)
            for name,value in guard.initial.items():
                arrays['initial_'+name]=value
            common.episode_unit(run,'validation',key,row=row,arrays=arrays)
            rows[arm].append(row);completed+=1
            common.write_json(run/'heartbeat.json',{'status':'RUNNING','stage':'short recovery '+phase,
                'phase':phase,'arm':arm,'seed':entry['seed'],'episodes_done':completed,
                'episodes_planned':len(payload['resets'])*3,'updated_utc':common.now_utc()})
            print(f"{phase} {completed}/{len(payload['resets'])*3} {arm} seed={entry['seed']} success={row['success']} queries={row['teacher_queries']}",flush=True)
    result=analyze(rows,phase,len(payload['resets']))
    result['charged_active_seconds']=budget.inner.state['spent_seconds']
    common.write_json(run/phase/'RESULT.json',result)
    return result


class TimedBaseline:
    def __init__(self,student):
        self.student=student
        self.times=[]
    def begin_episode(self,seed):
        self.times=[]
    def chunk(self,window):
        self.student.synchronize()
        started=time.perf_counter()
        value=self.student.chunk(window)
        self.student.synchronize()
        self.times.append((time.perf_counter()-started)*1000)
        return value
    def synchronize(self):
        self.student.synchronize()
    @property
    def latencies_p50(self):
        return np.quantile(self.times,.5)
    @property
    def latencies_max(self):
        return max(self.times)


def main(argv=None):
    args_list=list(sys.argv[1:] if argv is None else argv)
    if common.detach_entry('research.fte_followup.recovery_validation',args_list,DEFAULT_RUN):
        return 0
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',default=str(DEFAULT_RUN))
    parser.add_argument('--rehearsal',action='store_true')
    parser.add_argument('--user-note',required=True)
    args=parser.parse_args(args_list)
    from spatial.backend import RealBackend
    run=Path(args.run)
    backend=student=teacher=None
    with common.worker_session(run,stage='short recovery validation',device='cuda'):
        try:
            backend=RealBackend('cuda')
            path=run/'VALIDATION_CONFIG.json'
            config=common.read_json(path) if path.exists() else freeze(run,backend,args.rehearsal)
            if bool(config['rehearsal_only'])!=args.rehearsal:
                raise ValueError('rehearsal and scientific identities cannot be mixed')
            validate_loaded_contract(run,config)
            student=bridge.FTE6Server(common.read_json(MODEL_RUN/'BRIDGE_CONFIG.json'),config['source_student'],
                                      device='cuda',run_dir=MODEL_RUN)
            teacher=AcceleratedTeacher()
            servers={'fte_baseline':TimedBaseline(student),
                     'student_replan_control':InstrumentedRecovery(student,StudentReplan(student),'student_replan'),
                     'short_teacher_assistance':InstrumentedRecovery(student,teacher,'teacher_ddim25')}
            screening=execute_phase(run,'screen',config,backend,servers,args.user_note)
            if screening is None:
                return 0
            if args.rehearsal:
                status='REHEARSAL_COMPLETE'
            elif not screening['registered_signal_passed']:
                status='SCREEN_COMPLETE_NO_REGISTERED_GAIN'
            else:
                confirmation=execute_phase(run,'confirmation',config,backend,servers,args.user_note)
                if confirmation is None:
                    return 0
                status='CONFIRMED_HOME_STATE_GAIN' if confirmation['registered_signal_passed'] else 'CONFIRMATION_COMPLETE_NOT_REPLICATED'
            common.write_json(run/'FINAL.json',{'status':status,'screen_result':str(run/'screen/RESULT.json'),
                'confirmation_executed':status.startswith('CONFIRMED') or status.startswith('CONFIRMATION'),
                'conditional_decision_rule':config['gate'],'scope':'home state subsets, not broad spatial generalization',
                'completed_utc':common.now_utc()})
            print(status,flush=True)
        finally:
            if teacher is not None:teacher.close()
            if student is not None:student.teacher.close()
            if backend is not None:backend.close()
    return 0


if __name__=='__main__':
    raise SystemExit(main())
