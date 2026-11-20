import math
from research.skill_recovery import common
from research.p1_closeout import contract as p1
from research.matched_execution_loss import config as n11
ROOT=common.ROOT;PLAN=ROOT/'plans/20261011_teacher_reachability';RUN=ROOT/'runs/teacher_reachability_20261011'

def sources():
    result=n11.sources()
    for folder in ('research/teacher_reachability','operations/teacher_reachability'):
        for p in (ROOT/folder).glob('*'):
            if p.suffix in ('.py','.ps1'):result[p.relative_to(ROOT).as_posix()]=common.sha256_file(p)
    for p in ROOT.glob('*N12教师可达性*.bat'):result[p.relative_to(ROOT).as_posix()]=common.sha256_file(p)
    return result

def prepare():
    if (RUN/'PIPELINE_STATE.json').exists():raise ValueError('N12 already launched')
    base=n11.load();n11.validate(base);selection=common.read_json(PLAN/'SELECTION.json')
    if common.sha256_file(n11.RUN/'RESULT.json')!=selection['source_result_sha256']:raise ValueError('N12 selection source drift')
    if len(selection['selected'])!=6:raise ValueError('N12 requires the frozen six-state diagnosis')
    inputs=dict(base['inputs']);inputs[str(PLAN/'SELECTION.json')]=common.sha256_file(PLAN/'SELECTION.json')
    inputs[str(n11.RUN/'RESULT.json')]=common.sha256_file(n11.RUN/'RESULT.json')
    cfg={'schema':'n12-teacher-reachability-v1','run':str(RUN),'sources':sources(),'inputs':inputs,'selection':selection['selected'],
        'teacher':'unchanged DDPM100 through TeacherSixServer raw[1:7] serving','mode':'h6','max_steps':1000,'episodes':6,
        'cap_hours':.75,'max_teacher_calls':1202,'planned_max_calls':1002,'replay_call_allowance':200,
        'inference_seed_rule':'1000000 + reset_seed','camera_health':base['camera_health'],'new_training_updates':0,'new_states':0,
        'reading_rules':{'teacher_reachability_signal':'teacher solves at least4 of6 selected reset states -> supports further supervision/behavior diagnosis, not proof it recovers late student states',
                         'reference_fails_selected_set':'teacher solves0/6 -> do not assume these cases are solved by this teacher; not proof of physical impossibility',
                         'mixed_reference_result':'teacher solves1..3/6 -> keep individual trajectories and unresolved reachability; no seed chasing',
                         'technical_failure':'unhealthy camera, drift, missing evidence, call/time cap failure is not policy failure'},
        'scope':'post-hoc diagnosis on reused student-failure states, one teacher inference seed each; not confirmation or learned-method gain',
        'automatic_downstream':False}
    cfg['digest']=p1.digest(cfg);common.write_json(PLAN/'CONTRACT.json',cfg);common.write_json(PLAN/'READINESS.json',{'status':'PREPARED_NOT_LAUNCHED','digest':cfg['digest'],'episodes':6,'training_updates':0});return cfg

def load():return common.read_json(PLAN/'CONTRACT.json')
def validate(cfg):
    if p1.digest({k:v for k,v in cfg.items() if k!='digest'})!=cfg['digest']:raise ValueError('N12 contract drift')
    if sources()!=cfg['sources']:raise ValueError('N12 source drift')
    for p,sha in cfg['inputs'].items():
        if common.sha256_file(p)!=sha:raise ValueError('N12 input drift: '+p)
def decide(cfg,rows):
    if len(rows)!=6 or len({r['reset_seed'] for r in rows})!=6 or any(not r['valid'] or not r['camera_health_all_valid'] for r in rows):raise ValueError('N12 complete qualified set required')
    count=sum(r['success'] for r in rows);label='teacher_reachability_signal' if count>=4 else 'reference_fails_selected_set' if count==0 else 'mixed_reference_result'
    return {'reading':label,'successes':count,'count':6,'rule':cfg['reading_rules'][label],'automatic_downstream':False}
