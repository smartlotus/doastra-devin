from pathlib import Path
from research.skill_recovery import common
from research.p1_closeout import contract as p1
from research.teacher_reachability import config as n12
from research.in_situ_relabel import config as n13
ROOT=common.ROOT;PLAN=ROOT/'plans/20261011_late_reachability';RUN=ROOT/'runs/late_reachability_20261011'

def sources():
    result=n12.sources()
    for folder in ('research/late_reachability','operations/late_reachability'):
        for p in (ROOT/folder).glob('*'):
            if p.suffix in ('.py','.ps1'):result[p.relative_to(ROOT).as_posix()]=common.sha256_file(p)
    for p in ROOT.glob('*N14晚期可达性*.bat'):result[p.name]=common.sha256_file(p)
    return result

def prepare():
    if (RUN/'PIPELINE_STATE.json').exists():raise ValueError('launched N14 is immutable')
    n13.validate(n13.load())
    result=common.read_json(n13.RUN/'RESULT.json');rows=sorted([r for r in result['rows'] if not r['success']],key=lambda r:r['reset_seed'])
    if len(rows)!=3 or any(r['steps']!=1000 for r in rows):raise ValueError('three complete N13 failures required')
    inputs=dict(n12.load()['inputs']);selection=[]
    for row in rows:
        key=f"candidate_6101|{row['reset_seed']}|h6";folder=n13.RUN/'relabel/units/relabel'
        import hashlib
        stem=hashlib.sha256(key.encode()).hexdigest()
        for suffix in ('.json','.npz'):
            p=folder/(stem+suffix);inputs[str(p)]=common.sha256_file(p)
        selection.append({'seed':row['reset_seed'],'initial_state_sha256':row['initial_state_sha256'],'source_run':str(n13.RUN/'relabel'),
            'source_key':key,'previous_failure':row['stage']})
    for p in (n13.RUN/'RESULT.json',PLAN/'RESEARCH_PLAN.md'):
        inputs[str(p)]=common.sha256_file(p)
    candidate=Path(n13.load()['student_run']);pointer=common.read_json(candidate/'CHECKPOINT.json')['current']
    for p in (candidate/'CHECKPOINT.json',candidate/pointer['file'],candidate/'RESULT.json'):
        inputs[str(p)]=common.sha256_file(p)
    cfg={'schema':'n14-late-reachability-v1','run':str(RUN),'sources':sources(),'inputs':inputs,'selection':selection,
        'student_run':str(candidate),'student_endpoint_sha256':pointer['sha256'],'prefix_steps':600,'max_steps':1000,'episodes':6,
        'arms':['student','teacher'],'cap_hours':.5,'max_teacher_calls':221,'planned_teacher_calls':201,'replay_call_allowance':20,
        'prefix_tolerance':1e-8,'camera_health':n12.load()['camera_health'],'training_updates':0,'new_states':0,
        'reading_rules':{'late_reference_signal':'at least two teacher-only wins and zero student-only wins on three exactly paired late states',
            'late_recovery_not_established':'complete paired matrix misses the rule; close this exact test, no extra states/seeds/calls'},
        'scope':'reference recovery from scripted600-step student prefixes on three reused development failures; no learning, confirmation or novelty',
        'automatic_downstream':False}
    cfg['digest']=p1.digest(cfg);common.write_json(PLAN/'CONTRACT.json',cfg);return cfg

def load():return common.read_json(PLAN/'CONTRACT.json')
def validate(cfg):
    if p1.digest({k:v for k,v in cfg.items() if k!='digest'})!=cfg['digest']:raise ValueError('N14 contract drift')
    if sources()!=cfg['sources']:raise ValueError('N14 source drift')
    for p,sha in cfg['inputs'].items():
        if common.sha256_file(p)!=sha:raise ValueError('N14 input drift: '+p)

def decide(cfg,rows):
    expected={(s['seed'],arm) for s in cfg['selection'] for arm in cfg['arms']}
    if len(rows)!=len(expected) or {(r['reset_seed'],r['arm']) for r in rows}!=expected or any(not r['valid'] for r in rows):raise ValueError('N14 complete valid paired matrix required')
    win=loss=0
    for entry in cfg['selection']:
        pair={r['arm']:r for r in rows if r['reset_seed']==entry['seed']}
        if pair['student']['late_state_sha256']!=pair['teacher']['late_state_sha256'] or pair['student']['late_camera_sha256']!=pair['teacher']['late_camera_sha256']:
            raise ValueError('N14 late state/camera pairing failure')
        win+=pair['teacher']['success'] and not pair['student']['success']
        loss+=pair['student']['success'] and not pair['teacher']['success']
    label='late_reference_signal' if win>=2 and loss==0 else 'late_recovery_not_established'
    return {'reading':label,'teacher_only_wins':int(win),'student_only_wins':int(loss),'count':len(cfg['selection']),'rule':cfg['reading_rules'][label]}
