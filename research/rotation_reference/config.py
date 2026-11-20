from pathlib import Path
from research.skill_recovery import common,teacher_feature_bridge as bridge
from research.p1_closeout import contract
from research.terminal_development import config as prior

ROOT=common.ROOT;PLAN=ROOT/'plans/20261012_rotation_reference';RUN=ROOT/'runs/rotation_reference_20261012'
NATIVE=ROOT/'reports/rotation_reference_20261012/NATIVE_ACCEPTANCE.json'

def sources():
    out=dict(prior.sources())
    for folder in ('research/rotation_reference','operations/rotation_reference'):
        for p in (ROOT/folder).glob('*'):
            if p.suffix in ('.py','.ps1'):out[str(p.relative_to(ROOT))]=common.sha256_file(p)
    for p in ROOT.glob('*N25旋转可恢复性*.bat'):out[p.name]=common.sha256_file(p)
    for p in ('research/teacher_reachability/evaluate.py','research/late_supervision/data.py'):
        out[p]=common.sha256_file(ROOT/p)
    return out

def build():
    old=prior.load();prior.validate(old)
    audit=ROOT/'reports/terminal_development_20261012/N24_RAW_AUDIT.json';result=common.read_json(audit)
    if result['status']!='PASS' or result['reading']['reading']!='no_terminal_transfer_signal':raise ValueError('N25 requires audited closed N24')
    selection_path=PLAN/'SELECTION.json';selection=common.read_json(selection_path)['selection']
    inputs=dict(old['inputs']);cells=[]
    for i,case in enumerate(selection):
        for name in (('early','late') if i%2==0 else ('late','early')):
            cut=case['cuts'][name]
            cells.append({**case,'id':f"{case['model']}|{case['seed']}|{name}",'cut_name':name,'cut_step':cut['step'],
                'expected_camera_sha256':cut['camera_sha256'],'source_prefix_action_sha256':cut['prefix_action_sha256']})
        import hashlib
        stem=hashlib.sha256(case['source_key'].encode()).hexdigest();folder=Path(case['source_run'])/'units'/case['source_stage']
        for suffix in ('.json','.npz'):inputs[str(folder/(stem+suffix))]=common.sha256_file(folder/(stem+suffix))
    for p in (selection_path,PLAN/'RESEARCH_PLAN.md',audit,prior.RUN/'RESULT.json'):
        inputs[str(p)]=common.sha256_file(p)
    teacher=bridge.load_protocol()['teacher']
    return {'schema':'n25-early-late-reference-v1','run':str(RUN),'sources':sources(),'inputs':inputs,'cells':cells,
        'camera_health':old['camera_health'],'prefix_tolerance':1e-8,'teacher_weights_sha256':teacher['weights_sha256'],
        'teacher_scheduler':'DDPMScheduler','teacher_nfe':100,'raw_slice':[1,7],'continuation_steps':400,
        'episodes':4,'max_teacher_calls':288,'scheduled_max_calls':268,'technical_replay_allowance':20,'cap_hours':1/3,
        'reading_rules':{'late_recoverability_lost':'both early cells succeed and both late cells fail within the fixed400-step continuation',
            'angular_reference_recoverable':'all four cells physically succeed within their fixed continuation',
            'bounded_reference_recovery_not_demonstrated':'all four cells fail; no recovery demonstrated within this scope, not impossibility',
            'mixed_reference_outcomes':'any other complete pattern; retain uncertainty without more states, calls or time'},
        'teacher_seed_rule':'SHA256(weights SHA|reset seed|cut step|absolute query step), first8 bytes little endian mod(2^31-1); one sampled raw chunk per unique query input',
        'new_reset_states':0,'training_updates':0,'automatic_downstream':False,
        'scope':'two reused development states by two time cuts; not four independent states, causal yaw isolation, learning, confirmation or novelty'}

def prepare():
    if (RUN/'PIPELINE_STATE.json').exists():raise ValueError('launched N25 identity immutable')
    cfg=build();native=common.read_json(NATIVE)
    if native['status']!='PASS' or native['runtime_sources']!=cfg['sources']:raise ValueError('native acceptance mismatch')
    cfg['inputs'][str(NATIVE)]=common.sha256_file(NATIVE);cfg['digest']=contract.digest(cfg)
    common.write_json(PLAN/'CONTRACT.json',cfg);return cfg

def load():return common.read_json(PLAN/'CONTRACT.json')

def validate(cfg):
    if contract.digest({k:v for k,v in cfg.items() if k!='digest'})!=cfg['digest']:raise ValueError('N25 contract drift')
    if sources()!=cfg['sources']:raise ValueError('N25 source drift')
    for p,sha in cfg['inputs'].items():
        if common.sha256_file(p)!=sha:raise ValueError('N25 input drift: '+p)

def decide(cfg,rows):
    if len(rows)!=4 or len(cfg['cells'])!=4 or {r['cell_id'] for r in rows}!={c['id'] for c in cfg['cells']} or any(not r['valid'] or not r['camera_health_all_valid'] for r in rows):raise ValueError('complete healthy N25 cells required')
    table={r['cell_id']:bool(r['success']) for r in rows};early=[table[c['id']] for c in cfg['cells'] if c['cut_name']=='early'];late=[table[c['id']] for c in cfg['cells'] if c['cut_name']=='late']
    if all(early) and not any(late):label='late_recoverability_lost'
    elif all(early+late):label='angular_reference_recoverable'
    elif not any(early+late):label='bounded_reference_recovery_not_demonstrated'
    else:label='mixed_reference_outcomes'
    return {'reading':label,'rule':cfg['reading_rules'][label],'successes':table}
