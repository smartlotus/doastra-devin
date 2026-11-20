from pathlib import Path
import hashlib
from research.skill_recovery import common
from research.p1_closeout import contract as p1
from research.late_supervision import config as n15
ROOT=common.ROOT;PLAN=ROOT/'plans/20261011_teacher_stability';RUN=ROOT/'runs/teacher_stability_20261011'

def sources():
    result=n15.sources()
    for folder in ('research/teacher_stability','operations/teacher_stability'):
        for p in (ROOT/folder).glob('*'):
            if p.suffix in ('.py','.ps1'):result[p.relative_to(ROOT).as_posix()]=common.sha256_file(p)
    for p in ROOT.glob('*N16教师稳定性*.bat'):result[p.name]=common.sha256_file(p)
    return result

def prepare():
    if (RUN/'PIPELINE_STATE.json').exists():raise ValueError('N16 launched identity immutable')
    base=n15.load();n15.validate(base);state=common.read_json(n15.RUN/'PIPELINE_STATE.json')
    if state['status']!='DATA_UNQUALIFIED':raise ValueError('N16 requires the retained N15 qualification stop')
    row,_=common.episode_unit(n15.RUN/'collection','collection','20287008')
    selected=[next(q for q in row['queries'] if q['step']==step) for step in (612,618)]
    entry=next(e for e in base['selection'] if e['seed']==20287008);inputs=dict(base['inputs'])
    stem=hashlib.sha256(b'20287008').hexdigest();folder=n15.RUN/'collection/units/collection'
    for p in (folder/(stem+'.json'),folder/(stem+'.npz'),n15.RUN/'RESULT.json',PLAN/'RESEARCH_PLAN.md'):
        inputs[str(p)]=common.sha256_file(p)
    for q in selected:
        path=n15.RUN/'collection'/q['file']
        if common.sha256_file(path)!=q['sha256']:raise ValueError('N16 archived RGB drift')
        inputs[str(path)]=q['sha256']
    cfg={'schema':'n16-fixed-input-teacher-stability-v1','run':str(RUN),'sources':sources(),'inputs':inputs,
        'seed':20287008,'initial_state_sha256':entry['initial_state_sha256'],'source_run':str(n15.RUN/'collection'),'source_key':'20287008',
        'windows':[{**q,'path':str(n15.RUN/'collection'/q['file'])} for q in selected],'replay_steps':618,'replay_instances':3,
        'repetitions_per_archived_window':2,'max_teacher_calls':9,'planned_teacher_calls':7,'replay_call_allowance':2,'cap_hours':.25,
        'camera_health':base['camera_health'],'physical_tolerance':1e-8,'training_updates':0,'new_reset_states':0,
        'primary':'exact raw16 and served[1:7] byte equality; maximum absolute served errors retained without threshold tuning',
        'reading_rules':{'fixed_input_inference_variability':'at least one exact input/seed pair produces differing raw16 outputs within this process',
            'fixed_input_historical_shift':'within-process duplicate raw16 outputs match but at least one differs from original saved output',
            'rendering_input_sensitivity':'archived static outputs stable and paired replay pixels differ, with changed fixed-seed raw16 output',
            'rendering_variation_without_output_change':'paired replay pixels differ but their fixed-seed raw16 outputs remain unchanged',
            'not_reproduced_on_fixed_bank':'raw16 outputs and replay pixels are stable on this bank; retain earlier discrepancy as unresolved'},
        'scope':'two reused archived windows and three paired native replay windows; no recovery rollout, learning, confirmation or novelty',
        'automatic_downstream':False}
    cfg['digest']=p1.digest(cfg);common.write_json(PLAN/'CONTRACT.json',cfg);return cfg

def load():return common.read_json(PLAN/'CONTRACT.json')
def validate(cfg):
    if p1.digest({k:v for k,v in cfg.items() if k!='digest'})!=cfg['digest']:raise ValueError('N16 contract drift')
    if sources()!=cfg['sources']:raise ValueError('N16 source drift')
    for p,sha in cfg['inputs'].items():
        if common.sha256_file(p)!=sha:raise ValueError('N16 input drift: '+p)

def decide(cfg,within,historical,render_changes,render_output_changes):
    if not within:label='fixed_input_inference_variability'
    elif not historical:label='fixed_input_historical_shift'
    elif render_changes and render_output_changes:label='rendering_input_sensitivity'
    elif render_changes:label='rendering_variation_without_output_change'
    else:label='not_reproduced_on_fixed_bank'
    return {'reading':label,'rule':cfg['reading_rules'][label],'within_process_raw16_stable':within,'historical_raw16_matches':historical,
        'replay_pixel_variation':render_changes,'replay_raw16_variation':render_output_changes}
