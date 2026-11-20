"""Bounded successor identity; parent qualification artifacts remain immutable."""
from pathlib import Path
import hashlib
import json
import time
from research.matched_labeler.packet import canonical
from research.matched_labeler.budget import read,write
from .rules import ROOTS,registered_prefixes

ROOT=Path(__file__).resolve().parents[2]
PLAN=ROOT/'plans/20261020_matched_labeler_science_v1'
RUN=ROOT/'runs/matched_labeler_science_20261020_v1'
REPORT=ROOT/'reports/20261020_matched_labeler_science_v1'
PARENT_RUN=ROOT/'runs/matched_labeler_qualification_20261020_v2'
PARENT_REPORT=ROOT/'reports/20261020_matched_labeler_qualification_v1'
CALL_CAPS=dict(live_controls=2080,live_physics=104000,trial_controls=164736,trial_physics=8236800,
    generations=308,denoising_steps=30800,renders=4968,environment_constructors=1,model_constructors=1,
    data_constructors=1,renderer_constructors=1,resets=5,packet_restores=6,packet_captures=6,
    explicit_forward=10,teacher_loads=1,constructor_cnn_shape_forwards=1,action_calls=1840,
    cnn_forwards=308,unet_forwards=30800,torch_randn_calls=31000,scheduler_set_timesteps=308,
    processor_forward_calls=3680,scene_updates=4968,native_copies=384,native_data_decodes=6,
    planning_sweeps=8,candidate_attempts=384,optimizer_updates=0)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_contract():
    c=read(PLAN/'CONTRACT.json')
    if hashlib.sha256(canonical({k:v for k,v in c.items() if k!='digest'}).encode()).hexdigest()!=c['digest']:
        raise ValueError('Science contract digest differs')
    for path,value in c['inputs_sha256'].items():
        if sha(path)!=value:raise ValueError('Frozen successor input drift: '+path)
    return c


def prepare():
    started=time.monotonic()
    if (PLAN/'CONTRACT.json').exists():return load_contract()
    parent=read(PARENT_REPORT/'QUALIFICATION_RESULT.json')
    if parent['status']!='PASS_MATCHED_STATE_AND_TEACHER_RESTORATION_QUALIFICATION':
        raise ValueError('Parent engineering qualification not accepted')
    previous=read(ROOT/'plans/20261020_matched_labeler_qualification_v2/CONTRACT.json')
    # Most parent sources are unchanged; shared entry will now include the new route.
    source_paths={Path(p) for p in previous['inputs_sha256'] if p!=str(ROOT/'scripts/run.ps1')}
    source_paths.update(Path(__file__).parent.glob('*.py'))
    source_paths.update([ROOT/'scripts/run.ps1',ROOT/'operations/matched_labeler_science/entry.ps1',
        ROOT/'tests/test_matched_labeler_science_rules.py',ROOT/'tests/test_matched_labeler_science_budget.py',
        ROOT/'research/privileged_native_cut/geometry.py',ROOT/'src/spatial/expert.py',
        PARENT_REPORT/'QUALIFICATION_RESULT.json',PARENT_RUN/'BUDGET.json',PARENT_RUN/'RAW_QUALIFICATION.json',
        PARENT_REPORT/'NATIVE_EVIDENCE_IDENTITY.json',ROOT/'plans/20261020_matched_labeler_qualification_v2/CONTRACT.json',
        REPORT/'EXECUTION_DESIGN.md'])
    # Verify reuse of actual qualified core snapshot/packet/teacher source, not old claims.
    for path in source_paths:
        expected=previous['inputs_sha256'].get(str(path))
        if path==ROOT/'scripts/run.ps1':
            before=REPORT/'run.ps1.before'
            line=b"  $Allowed += 'research.matched_labeler_science.cli'"
            if sha(before)!=expected or path.read_bytes().replace(line+b'\r\n',b'').replace(line+b'\n',b'').splitlines()!=before.read_bytes().splitlines():
                raise ValueError('Shared entry has changes beyond the successor whitelist')
            continue
        if expected and sha(path)!=expected:raise ValueError('Qualified parent core changed: '+str(path))
    pool=read(ROOT/'reports/20261019_l2_qualification_repair_v1/ROOT_POOL_PROPOSAL.json')
    def ints(value):
        if type(value) is int:return {value}
        if isinstance(value,dict):return set().union(*(ints(v) for v in value.values()))
        if isinstance(value,list):return set().union(*(ints(v) for v in value))
        return set()
    exclusions=ints(pool)|set(previous['technical_seed'] for _ in [0])
    if any(root in exclusions for root in ROOTS):raise ValueError('Prospective root overlaps declared prior pool')
    c=dict(schema='matched-labeler-science-v1',authority='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016; latest human continue-plan; Astra ADOPT_BOUNDED_SCIENTIFIC_PREFIX_AND_LABELER_BRANCHES_V1 sets scientific scope',
        roots=list(ROOTS),prefixes=registered_prefixes(),seed_offset=1007101,
        root_exclusion_scope='Declared prior/reserved metadata; actual initial fingerprints checked at execution; global pretraining overlap UNKNOWN',
        call_caps=CALL_CAPS,parent_digest=parent['contract_digest'],parent_actual=parent['actual'],
        parent_remaining=parent['parent_remaining'],parent_time_reservation_s=600,successor_time_budget_s=3600,
        preparation_audit_reservation_s=60,worker_supervision_wall_cap_s=3540,
        worker_compute_wall_cap_s=3500,output_cap_bytes=1024**3,disk_floor_bytes=2*1024**3,
        parent_retained_bytes=read(PARENT_REPORT/'NATIVE_EVIDENCE_IDENTITY.json')['bytes'],
        qualification_reuse='Exact measured core; no additional native preflight; actual prospective cut restore/rerender checks required',
        selection='Eachrootfirstpast7consecutivepositionstateswithyaw>5andnoearlierjoint,initialstatecounts;stop selectedprefix immediately; laterconditionstillrunswithoutsecondcut',
        per_prefix_controls=400,per_branch_controls=120,absolute_horizon=1000,
        controller_order=['teacher','primitive'],primitive_sweeps_per_cut=4,candidates_per_sweep=48,
        max_trial_path_controls=429,primitive_live_cadence=6,
        primitive_rule='Existing geometry.paths+score,first strict minimum; execute6lanes then recheck; retainselectedpathcursoruntilend,thennew sweep; truncate at120/abs1000;noextra sweep',
        success='same-state distance<=.015m and wrapped yaw<=5deg; first-hit stops; no stable-hold qualification',
        no_retry=True,no_training=True,no_confirmatory_roots=True,
        counters='Precharge entire bounded trial before execution; actual completed substeps are independently retained. Python mj_step calls are counted in memory; persisted counters at trial/control boundaries.',
        source_preparation_s=time.monotonic()-started,inputs_sha256={str(path):sha(path) for path in sorted(source_paths)})
    if time.monotonic()-started>30:raise RuntimeError('Source preparation reservation exceeded before native launch')
    c['digest']=hashlib.sha256(canonical(c).encode()).hexdigest()
    write(PLAN/'CONTRACT.json',c)
    write(REPORT/'SOURCE_PREPARATION.json',dict(status='PREPARED_NOT_STARTED',digest=c['digest'],inputs=len(source_paths),wall_s=time.monotonic()-started))
    return c
