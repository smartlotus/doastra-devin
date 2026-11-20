from pathlib import Path
from copy import deepcopy
import hashlib
from research.skill_recovery import common
from research.p1_closeout.contract import digest
from research.angular_supervision import config as prior

ROOT=common.ROOT;PLAN=ROOT/'plans/20261012_initial_block_diagnostic';RUN=ROOT/'runs/initial_block_20261012'
NATIVE=ROOT/'reports/initial_block_20261012/NATIVE_ACCEPTANCE.json'


def sources():
    out=dict(prior.sources())
    for folder in ('research/initial_block','operations/initial_block'):
        for p in (ROOT/folder).glob('*'):
            if p.suffix in ('.py','.ps1'):out[str(p.relative_to(ROOT))]=common.sha256_file(p)
    for p in ROOT.glob('*N28首块诊断*.bat'):out[p.name]=common.sha256_file(p)
    return out


def build():
    old=prior.load();prior.validate(old)
    report=ROOT/'reports/angular_supervision_20261012/N27_RAW_AUDIT.json'
    audit=common.read_json(report)
    if audit['status']!='PASS' or audit['reading']['reading']!='angular_local_gain_not_established':raise ValueError('audited closed N27 required')
    cfg={k:deepcopy(old[k]) for k in ('train','feature_dim','head','action_stats','camera_health','prefix_tolerance','elapsed_time_policy')}
    inputs=dict(old['inputs'])
    for p in (report,PLAN/'RESEARCH_PLAN.md',prior.RUN/'RESULT.json',ROOT/'plans/20261012_banked_rotation_reference/CONTRACT.json'):inputs[str(p)]=common.sha256_file(p)
    manifest=common.read_json(old['angular_manifest']);states=deepcopy([s for s in old['states'] if s['id'].startswith('angular_')])
    for cell in states:
        query=next(q for q in manifest['samples'] if q['reset_seed']==cell['seed'] and q['step']==cell['cut_step'])
        if query['valid_lanes']!=6:raise ValueError('source first teacher block not fully executed')
        cell['teacher_query']=query
    models=['candidate_6101','candidate_6102'];endpoints={};anchors={}
    for model in models:
        path=prior.RUN/'training'/model;p=common.read_json(path/'CHECKPOINT.json')['current']
        endpoints[model]={'run':str(path),'endpoint_sha256':p['sha256']}
        for f in (path/'CHECKPOINT.json',path/'RESULT.json',path/p['file']):inputs[str(f)]=common.sha256_file(f)
        for cell in states:
            key=model+'|'+cell['id'];row,a=common.episode_unit(prior.RUN/'evaluation','evaluation',key)
            if row['success'] or not row['valid'] or row['endpoint_sha256']!=p['sha256']:raise ValueError('failed fixed anchor mismatch')
            anchors[key]=row
            stem=hashlib.sha256(key.encode()).hexdigest()
            for ext in ('.json','.npz'):
                f=prior.RUN/'evaluation/units/evaluation'/(stem+ext);inputs[str(f)]=common.sha256_file(f)
    cfg.update(schema='n28-one-initial-block-v1',run=str(RUN),sources=sources(),inputs=inputs,states=states,models=models,
        endpoints=endpoints,anchors=anchors,anchor_run=str(prior.RUN/'evaluation'),episodes=4,continuation_steps=400,
        cap_hours=1/30,training_updates=0,teacher_action_queries=0,new_reset_states=0,automatic_downstream=False,
        scope='one archived six-action teacher block, two reused angular states and two unchanged heads; oracle diagnostic, not student learning, confirmation or novelty',
        reading_rules={'initial_block_sufficient_on_fixed_cases':'all four oracle-initial-block continuations succeed versus four archived failed anchors',
            'partial_initial_block_sensitivity':'one to three succeed; retain exact pattern without another prefix length',
            'one_initial_block_insufficient':'all four fail; close one-block sufficiency without extra blocks, seeds or training'})
    return cfg


def prepare():
    if (RUN/'PIPELINE_STATE.json').exists():raise ValueError('launched N28 immutable')
    cfg=build();proof=common.read_json(NATIVE)
    if proof['status']!='PASS' or proof['runtime_sources']!=cfg['sources']:raise ValueError('N28 native acceptance mismatch')
    cfg['inputs'][str(NATIVE)]=common.sha256_file(NATIVE);cfg['digest']=digest(cfg);common.write_json(PLAN/'CONTRACT.json',cfg)
    return cfg


def load():return common.read_json(PLAN/'CONTRACT.json')


def validate(cfg):
    if digest({k:v for k,v in cfg.items() if k!='digest'})!=cfg['digest']:raise ValueError('N28 contract drift')
    if sources()!=cfg['sources']:raise ValueError('N28 source drift')
    for p,sha in cfg['inputs'].items():
        if common.sha256_file(p)!=sha:raise ValueError('N28 input drift:'+p)


def decide(cfg,rows):
    wanted={(c['id'],m) for c in cfg['states'] for m in cfg['models']}
    if len(rows)!=len(wanted) or {(r['state_id'],r['model']) for r in rows}!=wanted or any(not r['valid'] or not r['camera_health_all_valid'] for r in rows):raise ValueError('complete healthy N28 matrix required')
    wins=sum(bool(r['success']) for r in rows)
    label='initial_block_sufficient_on_fixed_cases' if wins==4 else 'one_initial_block_insufficient' if wins==0 else 'partial_initial_block_sensitivity'
    return {'reading':label,'rule':cfg['reading_rules'][label],'successes':wins,'count':len(rows)}
