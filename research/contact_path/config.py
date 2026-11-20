from pathlib import Path
import hashlib
from research.skill_recovery import common
from research.p1_closeout import contract as p1
from research.known_endgame import config as n18
ROOT=common.ROOT;PLAN=ROOT/'plans/20261011_contact_path';RUN=ROOT/'runs/contact_path_20261011'

def sources():
    result=n18.sources()
    for folder in ('research/contact_path','operations/contact_path'):
        for path in (ROOT/folder).glob('*'):
            if path.suffix in ('.py','.ps1'):result[path.relative_to(ROOT).as_posix()]=common.sha256_file(path)
    for path in ROOT.glob('*N19接触路径*.bat'):result[path.name]=common.sha256_file(path)
    return result

def pin(inputs,run,stage,key):
    stem=hashlib.sha256(key.encode()).hexdigest();folder=Path(run)/'units'/stage
    for ext in ('.json','.npz'):
        p=folder/(stem+ext);inputs[str(p)]=common.sha256_file(p)

def prepare():
    if (RUN/'PIPELINE_STATE.json').exists():raise ValueError('N19 launched identity immutable')
    prior=n18.load();n18.validate(prior);result=common.read_json(n18.RUN/'RESULT.json')
    if result['reading']['reading']!='local_gain_not_established':raise ValueError('N19 requires retained incomplete local learning signal')
    inputs=dict(prior['inputs']);selection=[]
    for model in prior['models']:
        row,_=common.episode_unit(n18.RUN/'evaluation','evaluation',model);pin(inputs,n18.RUN/'evaluation','evaluation',model)
        selection.append({'id':model,'source_run':str(n18.RUN/'evaluation'),'source_stage':'evaluation','source_key':model,'seed':row['reset_seed'],
            'initial_state_sha256':row['initial_state_sha256'],'steps':row['steps'],'success':row['success']})
    teacher=ROOT/'runs/late_supervision_20261011/collection';row,_=common.episode_unit(teacher,'collection','20287007');pin(inputs,teacher,'collection','20287007')
    selection.append({'id':'reference_teacher_source','source_run':str(teacher),'source_stage':'collection','source_key':'20287007','seed':20287007,
        'initial_state_sha256':row['initial_state_sha256'],'steps':row['steps'],'success':row['success']})
    for path in (PLAN/'RESEARCH_PLAN.md',n18.RUN/'RESULT.json'):inputs[str(path)]=common.sha256_file(path)
    cfg={'schema':'n19-substep-contact-path-v1','run':str(RUN),'sources':sources(),'inputs':inputs,'selection':selection,'units':5,
        'record_after_action':600,'cap_hours':1/3,'trace_tolerance':1e-8,'training_updates':0,'teacher_action_queries':0,'new_reset_seeds':0,
        'sampling':'each completed mj_step in each recorded high-level action, using read-only mj_contactForce; no extra step/forward',
        'moment_reference':'T_block center of mass xipos; robot-block contact wrench only, excludes table/gravity',
        'reading_rules':{'contact_rotation_profile':'failed candidate has larger absolute robot-contact angular impulse and yaw excursion than successful candidate and source teacher; observation supports geometric/orientation-sensitive learning diagnosis, not causal proof',
            'contact_profile_unresolved':'the fixed contact/rotation ordering does not hold or active contacts are absent; retain geometry/forces and do not invent a mechanism'},
        'scope':'five newly instrumented exact scripted replays of one reused development state; not new policy outcomes or learned method',
        'automatic_downstream':False}
    cfg['digest']=p1.digest(cfg);common.write_json(PLAN/'CONTRACT.json',cfg);return cfg

def load():return common.read_json(PLAN/'CONTRACT.json')
def validate(cfg):
    if p1.digest({k:v for k,v in cfg.items() if k!='digest'})!=cfg['digest']:raise ValueError('N19 contract drift')
    if sources()!=cfg['sources']:raise ValueError('N19 source drift')
    for p,sha in cfg['inputs'].items():
        if common.sha256_file(p)!=sha:raise ValueError('N19 input drift: '+p)

def decide(cfg,summary):
    if set(summary)!={s['id'] for s in cfg['selection']}:raise ValueError('N19 complete replay matrix required')
    bad=summary['candidate_6101'];good=summary['candidate_6102'];teacher=summary['reference_teacher_source']
    signal=bad['active_contact_samples']>0 and good['active_contact_samples']>0 and teacher['active_contact_samples']>0
    signal &= bad['absolute_angular_impulse_Nms']>max(good['absolute_angular_impulse_Nms'],teacher['absolute_angular_impulse_Nms'])
    signal &= bad['max_yaw_error_deg']>max(good['max_yaw_error_deg'],teacher['max_yaw_error_deg'])
    label='contact_rotation_profile' if signal else 'contact_profile_unresolved'
    return {'reading':label,'rule':cfg['reading_rules'][label]}
