from pathlib import Path
import hashlib
from research.skill_recovery import common
from research.p1_closeout import contract as p1
from research.teacher_stability import config as n16
from research.late_reachability import config as n14
ROOT=common.ROOT;PLAN=ROOT/'plans/20261011_renderer_context';RUN=ROOT/'runs/renderer_context_20261011'

def sources():
    result=n16.sources()
    for folder in ('research/renderer_context','operations/renderer_context'):
        for p in (ROOT/folder).glob('*'):
            if p.suffix in ('.py','.ps1'):result[p.relative_to(ROOT).as_posix()]=common.sha256_file(p)
    for p in ROOT.glob('*N17渲染上下文*.bat'):result[p.name]=common.sha256_file(p)
    return result

def pin_unit(inputs,run,stage,key):
    stem=hashlib.sha256(key.encode()).hexdigest();folder=Path(run)/'units'/stage
    for ext in ('.json','.npz'):
        path=folder/(stem+ext);inputs[str(path)]=common.sha256_file(path)
    return common.episode_unit(run,stage,key)

def prepare():
    if (RUN/'PIPELINE_STATE.json').exists():raise ValueError('N17 launched identity immutable')
    previous=n16.load();n16.validate(previous);old=n14.load();inputs=dict(previous['inputs'])
    outcome=common.read_json(n16.RUN/'RESULT.json')
    if outcome['reading']['reading']!='not_reproduced_on_fixed_bank':raise ValueError('N17 question requires the retained stable bank')
    history=[]
    for arm in ('student','teacher'):
        row,arrays=pin_unit(inputs,n14.RUN/'evaluation','evaluation','20287007|'+arm)
        history.append({'source_run':str(n14.RUN/'evaluation'),'source_stage':'evaluation','source_key':'20287007|'+arm,
            'seed':20287007,'initial_state_sha256':row['initial_state_sha256'],'steps':row['steps'],'success':row['success']})
    row,arrays=pin_unit(inputs,n14.RUN/'evaluation','evaluation','20287008|teacher')
    index=int((arrays['captured_replan_steps']==618).nonzero()[0][0]);old_chunk=arrays['captured_predicted_chunks'][index].tolist();old_hashes=row['camera_receipts'][index]
    source=Path(old['student_run']);ptr=common.read_json(source/'CHECKPOINT.json')['current']
    for path in (source/'RESULT.json',source/'CHECKPOINT.json',source/ptr['file'],n16.RUN/'RESULT.json',PLAN/'RESEARCH_PLAN.md'):
        inputs[str(path)]=common.sha256_file(path)
    window=next(w for w in previous['windows'] if w['step']==618)
    cfg={'schema':'n17-renderer-context-factorial-v1','run':str(RUN),'sources':sources(),'inputs':inputs,'seed':previous['seed'],
        'initial_state_sha256':previous['initial_state_sha256'],'source_run':previous['source_run'],'source_key':previous['source_key'],
        'window':window,'history':history,'extra_provider_run':str(source),'extra_provider_sha256':ptr['sha256'],
        'cells':[{'id':f'{hist}_{aux}','warm_history':hist=='warm','extra_provider':aux=='extra'} for hist in ('cold','warm') for aux in ('minimal','extra')],
        'replay_steps':618,'max_teacher_calls':6,'planned_teacher_calls':4,'replay_call_allowance':2,'cap_hours':1/3,
        'camera_health':previous['camera_health'],'physical_tolerance':1e-8,'historical_camera_receipts':old_hashes,'historical_served_chunk':old_chunk,
        'reading_rules':{'context_input_output_signal':'at least one registered single-factor comparison changes both pixels and fixed-seed raw16 output',
            'context_pixels_only':'at least one comparison changes pixels but no comparison changes raw16 output',
            'context_output_without_pixels':'raw16 output changes without changed saved RGB/joint inputs; do not attribute solely to rendering',
            'context_not_reproduced':'all registered pixel and raw16 factor contrasts are unchanged; close this context version, no sweep'},
        'scope':'one reused target state, four prospective apparatus/history cells, no recovery rollout, training, independent confirmation or novelty',
        'automatic_downstream':False}
    cfg['digest']=p1.digest(cfg);common.write_json(PLAN/'CONTRACT.json',cfg);return cfg

def load():return common.read_json(PLAN/'CONTRACT.json')
def validate(cfg):
    if p1.digest({k:v for k,v in cfg.items() if k!='digest'})!=cfg['digest']:raise ValueError('N17 contract drift')
    if sources()!=cfg['sources']:raise ValueError('N17 source drift')
    for p,sha in cfg['inputs'].items():
        if common.sha256_file(p)!=sha:raise ValueError('N17 input drift: '+p)

def decide(cfg,contrasts):
    if set(contrasts)!={'extra_at_cold','extra_at_warm','history_at_minimal','history_at_extra'}:raise ValueError('N17 full factorial contrasts required')
    if any(v['pixels_changed'] and v['raw16_changed'] for v in contrasts.values()):label='context_input_output_signal'
    elif any(v['raw16_changed'] for v in contrasts.values()):label='context_output_without_pixels'
    elif any(v['pixels_changed'] for v in contrasts.values()):label='context_pixels_only'
    else:label='context_not_reproduced'
    return {'reading':label,'rule':cfg['reading_rules'][label]}
