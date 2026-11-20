"""Source-bound preparation; a new human instruction is required to freeze/run."""
import hashlib
import json
from pathlib import Path
from research.skill_recovery import common
from spatial.expert import expert_config

ROOT=common.ROOT
PLAN=ROOT/'plans/20261015_privileged_native_cut_feasibility'
RUN=ROOT/'runs/privileged_native_cut_feasibility_20261015'
REPORT=ROOT/'reports/privileged_native_cut_feasibility_20261015'
DRAFT=PLAN/'CONTRACT_DRAFT.json'
FROZEN=PLAN/'CONTRACT_FROZEN.json'
CASES=[dict(key='6101|recovery|2161015004',cut_step=360),dict(key='6102|recovery|2161015008',cut_step=300)]
CAPS=dict(live_controls=1340,live_substeps=67000,trial_controls=80012,trial_substeps=4000600,
    qualification_controls=12,planning_sweeps=50,candidate_attempts=2400,trial_copies=2402,
    live_restores=6,backend_initializations=6)
CASE_CAPS={x['key']:dict(live_controls=1000-x['cut_step'],live_substeps=(1000-x['cut_step'])*50,
    trial_controls=40006,trial_substeps=2000300,qualification_controls=6,planning_sweeps=25,
    candidate_attempts=1200,trial_copies=1201,live_restores=3) for x in CASES}
LABEL='原生断点特权专家可行性'
BATS=[prefix+LABEL+suffix+'.bat' for prefix,suffix in [('发车',''),('暂停',''),('恢复',''),('监控',''),('查看','状态'),('检查','准备')]]


def digest(c):return hashlib.sha256(json.dumps(c,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def shape(c,authorized=False):
    if c.get('digest')!=digest({k:v for k,v in c.items() if k!='digest'}):raise ValueError('contract digest changed')
    fixed=dict(schema='privileged-native-cut-v1',run=RUN.relative_to(ROOT).as_posix(),cases=CASES,
        caps=CAPS,case_caps=CASE_CAPS,cap_seconds=1800,case_seconds_cap=900,substeps=50,
        end_absolute_step=1000,success_dxy_m=.015,success_yaw_deg=5.,expert=expert_config(),
        parity_atol=1e-10,truth_atol=1e-8,reset_calls=0,new_reset_ids=0,DDPM_queries=0,
        student_forwards=0,optimizer_updates=0,automatic_downstream=False,
        demonstration_quality_gate_passed=False,max_trial_attempts=2)
    if any(c.get(n)!=v for n,v in fixed.items()):raise ValueError('fixed scope/resource/algorithm changed')
    if authorized and (c.get('status')!='FROZEN_AUTHORIZED' or c.get('launch_authorized') is not True or not c.get('authorization_source')):
        raise ValueError('specific new human launch instruction and frozen contract required')
    return c


def build():
    old=common.read_json(ROOT/'plans/20261015_control_transfer_teacher_reachability/CONTRACT_FROZEN.json')
    result=common.read_json(ROOT/'runs/control_transfer_teacher_20261015/RESULT.json')
    if result['status']!='COMPLETE' or result['reading']!='neither_fixed_teacher_case_recovered':
        raise ValueError('completed teacher-negative cycle required')
    proposal=common.read_json(PLAN/'PROPOSAL_DRAFT_V1.json')
    for n,h in {**proposal['input_sha256'],**proposal['static_source_sha256']}.items():
        if common.sha256_file(ROOT/n)!=h:raise ValueError('scientific preparation drift: '+n)
    inputs=dict(old['inputs']);inputs.update(proposal['input_sha256'])
    for n in ['plans/20261015_privileged_native_cut_feasibility/PROPOSAL_DRAFT_V1.json',
              'plans/20261015_control_transfer_teacher_reachability/CONTRACT_FROZEN.json',
              'runs/control_transfer_teacher_20261015/RESULT.json']:
        inputs[n]=common.sha256_file(ROOT/n)
    sources=set(old['sources'])|set(proposal['static_source_sha256'])
    sources.update(p.relative_to(ROOT).as_posix() for p in Path(__file__).parent.glob('*.py'))
    sources.update(BATS+['operations/privileged_native_cut/entry.ps1','research/p1_closeout/pipeline.py'])
    c=dict(schema='privileged-native-cut-v1',status='PREPARED_NOT_AUTHORIZED',launch_authorized=False,
        authorization_source=None,run=RUN.relative_to(ROOT).as_posix(),cases=CASES,caps=CAPS,case_caps=CASE_CAPS,
        cap_seconds=1800,case_seconds_cap=900,substeps=50,end_absolute_step=1000,
        success_dxy_m=.015,success_yaw_deg=5.,expert=expert_config(),parity_atol=1e-10,truth_atol=1e-8,
        reset_calls=0,new_reset_ids=0,DDPM_queries=0,student_forwards=0,optimizer_updates=0,
        automatic_downstream=False,demonstration_quality_gate_passed=False,max_trial_attempts=2,
        source_run=old['source_run'],camera_health=old['camera_health'],inputs=inputs,
        sources={n:common.sha256_file(ROOT/n) for n in sorted(sources)},native_resources=old['native_resources'],
        seed_rule='root ID + sweep_index*100003, existing deterministic ranking/subset, cached float32 paths',
        pause_rule='Finish one admitted trial path of at most429 advances, or at most6 live controls, then persist complete native state and primitive/search cursor.',
        timing_rule='Check1800 global/900 per-case owned-worker seconds at trial/live safe boundaries; an admitted trial/chunk plus persistence/cleanup may finish beyond the boundary. Clean pause waiting excluded; crash wall gap conservatively charged.',
        counting_rule='Batch trial reservations are charged upper bounds. Committed actual controls/substeps and unknown interrupted remainder are reported separately; no silent refund.',
        resume_rule='Preserve candidate order and live selected queue. Committed trials reused by full state/path identity. An uncommitted deterministic trial can replay at most once with new charges; unknown prior reservation retained. Live replay consumes original1340 attempts.',
        legacy_overrides='Collection reset,500-step and240-second defaults are not used. Preserve primitive/objective/action constraints, original absolute1000 and explicit new resource caps.',
        scope='Two posthoc development cuts, one finite privileged controller. No physical-impossibility, student learning, qualified training data, independent confirmation or novelty claim.')
    c['digest']=digest(c);return shape(c)


def validate(c,authorized=False):
    shape(c,authorized)
    required={p.relative_to(ROOT).as_posix() for p in Path(__file__).parent.glob('*.py')}
    required.update(BATS+['operations/privileged_native_cut/entry.ps1','research/p1_closeout/pipeline.py'])
    if not required<=set(c['sources']):raise ValueError('runtime source closure incomplete')
    for n,h in {**c['sources'],**c['inputs']}.items():
        p=(ROOT/n).resolve();p.relative_to(ROOT.resolve())
        if common.sha256_file(p)!=h:raise ValueError('bound source/input changed: '+n)
    from research.student_state636 import native_resources
    if native_resources()!=c['native_resources']:raise ValueError('read-only native model/resources changed')
    return c
