from pathlib import Path
from copy import deepcopy
import hashlib
import numpy as np
from research.skill_recovery import common,teacher_feature_bridge as bridge
from research.p1_closeout.contract import digest
from research.coupled_transfer import config as prior

ROOT=common.ROOT;PLAN=ROOT/'plans/20261012_failure_recovery';RUN=ROOT/'runs/failure_recovery_20261012'
NATIVE=ROOT/'reports/failure_recovery_20261012/NATIVE_ACCEPTANCE.json'

def sources():
    out=dict(prior.sources())
    for p in ('research/banked_rotation/runner.py','research/rotation_reference/runner.py','research/teacher_reachability/evaluate.py'):
        out[p]=common.sha256_file(ROOT/p)
    for folder in ('research/failure_recovery','operations/failure_recovery'):
        for p in (ROOT/folder).glob('*'):
            if p.suffix in ('.py','.ps1'):out[str(p.relative_to(ROOT))]=common.sha256_file(p)
    for p in ROOT.glob('*N32真实失败可恢复性*.bat'):out[p.name]=common.sha256_file(p)
    return out

def build():
    p=prior.load();prior.validate(p)
    state=common.read_json(prior.RUN/'PIPELINE_STATE.json');audit_path=ROOT/'reports/coupled_transfer_20261012/N31_RAW_AUDIT.json';audit=common.read_json(audit_path)
    if state['status']!='COMPLETE' or common.owner_alive(prior.RUN) or audit['status']!='PASS' or audit['reading']['reading']!='transfer_not_established':raise ValueError('audited released N31 required')
    selection_path=prior.PLAN/'NEXT_SELECTION.json';selection=common.read_json(selection_path)
    if selection['source_contract_digest']!=p['digest'] or len(selection['selection'])!=2:raise ValueError('N32 preselected sources differ')
    inputs=dict(p['inputs']);cells=[]
    for case in selection['selection']:
        row,a=common.episode_unit(case['source_run'],case['source_stage'],case['source_key'])
        model=case['model'];seed=case['reset_seed'];opt=case['optimizer_seed'];losses=audit['phases']['screen']['discordances'][str(opt)]['control_only']
        if seed!=min(losses) or row['success'] or row['steps']!=1000 or case['cut_step']!=600 or row['endpoint_sha256']!=p['endpoints'][model]['endpoint_sha256']:raise ValueError('N32 selected loss identity')
        stem=hashlib.sha256(case['source_key'].encode()).hexdigest();folder=Path(case['source_run'])/'units'/case['source_stage']
        for ext,key in (('.npz','source_npz_sha256'),('.json','source_receipt_sha256')):
            f=folder/(stem+ext)
            if common.sha256_file(f)!=case[key]:raise ValueError('selected source changed')
            inputs[str(f)]=case[key]
        if hashlib.sha256(np.ascontiguousarray(a['action_xy'][:600]).tobytes()).hexdigest()!=case['source_prefix_action_sha256']:raise ValueError('prefix changed')
        cells.append({**case,'id':model+'|'+str(seed)+'|cut600','seed':seed,'initial_state_sha256':case['source_initial_state_sha256'],
            'expected_camera_sha256':[{cam:v['sha256'] for cam,v in frame.items()} for frame in row['camera_receipts'][100]]})
    for f in (selection_path,audit_path,prior.RUN/'RESULT.json',PLAN/'RESEARCH_PLAN.md',prior.PLAN/'LITERATURE.md'):
        inputs[str(f)]=common.sha256_file(f)
    t=bridge.load_protocol()['teacher'];cfg={k:deepcopy(p[k]) for k in ('endpoints','feature_dim','head','action_stats','train','camera_health')}
    cfg.update(schema='n32-real-failure-recovery-v1',run=str(RUN),sources=sources(),inputs=inputs,cells=cells,
        arms=['student','teacher'],episodes=4,continuation_steps=400,prefix_tolerance=1e-8,max_teacher_calls=134,max_student_calls=134,
        teacher_weights_sha256=t['weights_sha256'],teacher_scheduler='DDPMScheduler',teacher_nfe=100,raw_slice=[1,7],
        teacher_seed_rule='SHA256(weights SHA|reset seed|cut step|absolute query step), first8 little endian mod(2^31-1)',
        caps_hours={'bank':1/30,'evaluation':1/3},elapsed_time_policy='advisory',training_updates=0,new_reset_states=0,
        scope='two result-selected genuine N31 loss states; bounded reference feasibility, not learning/independent confirmation/novelty')
    return cfg

def decide(cfg,rows):
    wanted={(c['id'],a) for c in cfg['cells'] for a in cfg['arms']}
    if len(rows)!=len(wanted) or {(r['cell_id'],r['arm']) for r in rows}!=wanted or any(not r['valid'] or not r['camera_health_all_valid'] for r in rows):raise ValueError('complete healthy N32 matrix required')
    table={c['id']:{a:next(bool(r['success']) for r in rows if r['cell_id']==c['id'] and r['arm']==a) for a in cfg['arms']} for c in cfg['cells']}
    if any(v['student'] for v in table.values()):label='student_reentry_changed'
    elif all(v['teacher'] for v in table.values()):label='both_losses_reference_recoverable'
    elif any(v['teacher'] for v in table.values()):label='reference_recovery_mixed'
    else:label='bounded_reference_recovery_not_demonstrated'
    return {'reading':label,'successes':table,'automatic_training':False}

def prepare():
    if (RUN/'PIPELINE_STATE.json').exists():raise ValueError('launched N32 immutable')
    cfg=build();proof=common.read_json(NATIVE)
    if proof['status']!='PASS' or proof['runtime_sources']!=cfg['sources']:raise ValueError('N32 native acceptance mismatch')
    cfg['inputs'][str(NATIVE)]=common.sha256_file(NATIVE);cfg['digest']=digest(cfg);common.write_json(PLAN/'CONTRACT.json',cfg);return cfg
def load():return common.read_json(PLAN/'CONTRACT.json')
def validate(cfg):
    if digest({k:v for k,v in cfg.items() if k!='digest'})!=cfg['digest']:raise ValueError('N32 contract drift')
    if sources()!=cfg['sources']:raise ValueError('N32 source drift')
    for p,sha in cfg['inputs'].items():
        if common.sha256_file(p)!=sha:raise ValueError('N32 input drift:'+p)
