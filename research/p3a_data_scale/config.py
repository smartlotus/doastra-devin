"""Entire conditional experiment frozen before collecting any new data."""
from pathlib import Path
import hashlib
import time
from research.matched_labeler.budget import read
from research.bounded_evidence_io import write_json as write
from research.matched_labeler.packet import canonical

ROOT=Path(__file__).resolve().parents[2]
PLAN=ROOT/'plans/20261020_p3a_data_scale_v2'
RUN=ROOT/'runs/p3a_data_scale_20261020_v2'
REPORT=ROOT/'reports/20261020_p3a_data_scale_v1'
STAGE_CAPS=dict(original_preparation=1200,preparation=3600,collection=4800,training=13200,evaluation=1200,audit=1200)
NATIVE_CAPS=dict(live_controls=64000,live_physics=3200000,replay_controls=64000,replay_physics=3200000,
    trial_controls=1600000,trial_physics=80000000,candidates=76800,candidate_restores=76800,
    replay_initial_restores=64,engineering_restores=0,scientific_reset=64,replay_reset=64,engineering_reset=0,
    model_constructors=4,data_constructors=8,renderer_constructors=4,renders=128128,forward_calls=128,
    sweeps=1600,teacher_calls=0,neural_calls=0,optimizer_updates=0)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_contract():
    c=read(PLAN/'CONTRACT.json')
    if hashlib.sha256(canonical({k:v for k,v in c.items() if k!='digest'}).encode()).hexdigest()!=c['digest']:raise ValueError('Frozen P3A digest differs')
    for path,value in c['source_sha256'].items():
        if sha(path)!=value:raise ValueError('P3A source drift:'+path)
    return c


def prepare():
    start=time.monotonic()
    if (PLAN/'CONTRACT.json').exists():return load_contract()
    old=read(ROOT/'plans/20261020_standard_reset_labeler_v2a/CONTRACT.json')
    sources={Path(p) for p in old['source_sha256'] if Path(p)!=ROOT/'scripts/run.ps1'}
    sources.update(Path(__file__).parent.glob('*.py'))
    sources.update([ROOT/'scripts/run.ps1',ROOT/'operations/p3a_data_scale/entry.ps1',
       ROOT/'tests/test_p3a_data_contract.py',ROOT/'tests/test_p3a_protocol.py',
       ROOT/'research/short01_act_model_20261017.py',ROOT/'research/short01_act_data_20261017.py',
       ROOT/'research/generalization/student_contract_v3.py',
       ROOT/'research/state_robust_visual_control_20261018/recovery_runtime.py',
       ROOT/'research/state_robust_visual_control_20261018/recovery_evaluation.py',
       ROOT/'research/state_robust_visual_control_20261018/masking.py',
       ROOT/'research/state_robust_visual_control_20261018/analysis.py',
       ROOT/'research/state_robust_visual_control_20261018/evaluation_commit.py',
       ROOT/'research/skill_recovery/rollout.py',ROOT/'research/skill_recovery/common.py',
       ROOT/'research/deployment_efficiency/g05_train.py',
       ROOT/'reports/20261019_l2_qualification_repair_v1/ROOT_POOL_PROPOSAL.json',
       REPORT/'ENGINEERING_SUCCESSOR_START.json',REPORT/'ROOT_DISJOINTNESS_PRECHECK.json',
       ROOT/'plans/20261018_state_robust_visual_control/recovery_v3/QUALIFICATION_CONTRACT.json',
       ROOT/'plans/20261018_state_robust_visual_control/recovery_v3/RUNTIME_REVISION_001.json',
       ROOT/'reports/state_robust_visual_control_20261018/P2_RECOVERY_REAL_QUALIFICATION.json',
       ROOT/'reports/20261020_standard_reset_labeler_v2/FINAL_AUDIT.json',
       ROOT/'reports/20261020_standard_reset_labeler_v2/LIVE_RGB_AND_TIME_AUDIT.json',REPORT/'EXECUTION_DESIGN.md'])
    source=Path('C:/Users/28389/Desktop/lerobot/so101-workspace')
    sources.add(source/'work/outputs/01-new-stage/training/act/checkpoints_2026-08-27_23-14/final_model/config.json')
    sources.update(ROOT.glob('*_P3A_DataScale.bat'))
    for path in [source/'envs/so101/Lib/site-packages/lerobot/policies/act/modeling_act.py',
                 source/'envs/so101/Lib/site-packages/lerobot/policies/act/configuration_act.py',
                 source/'work/pushT-so100/src/env_gym_ee.py',source/'work/pushT-so100/src/helper.py',
                 source/'cache/torch/hub/checkpoints/resnet18-f37072fd.pth',ROOT/'src/spatial/backend.py']:
        sources.add(path)
    rootcheck=read(REPORT/'ROOT_DISJOINTNESS_PRECHECK.json')
    if rootcheck['status']!='PASS_NO_REGISTERED_ID_COLLISION':raise ValueError('Prospective root collision not resolved')
    for path in sources:
        previous=None if path==ROOT/'scripts/run.ps1' else old['source_sha256'].get(str(path))
        if previous and sha(path)!=previous:raise ValueError('Qualified primitive/source input changed:'+str(path))
    trainroots=list(range(2036102100,2036102164));devroots=list(range(2036102200,2036102212))
    declared=read(ROOT/'reports/20261019_l2_qualification_repair_v1/ROOT_POOL_PROPOSAL.json')
    def integers(value):
        if type(value) is int:return {value}
        if isinstance(value,dict):return set().union(*(integers(item) for item in value.values()))
        if isinstance(value,list):return set().union(*(integers(item) for item in value))
        return set()
    excluded=integers(declared)|{2036102000,2036102010,2036102011,2036102029,2036102030,2036102031}
    if set(trainroots)&set(devroots) or set(trainroots+devroots)&excluded:raise ValueError('Declared root/split collision')
    units=[dict(ordinal=i,key=str(root)+'|'+('home' if i%2==0 else 'target_x_p030'),root=root,
       condition='home' if i%2==0 else 'target_x_p030',delta=[0.,0.] if i%2==0 else [.03,0.]) for i,root in enumerate(trainroots)]
    successor=read(REPORT/'ENGINEERING_SUCCESSOR_START.json')
    if successor['original_preparation_actual_s']>1200:raise ValueError('Original engineering cap exceeded')
    c=dict(schema='p3a-fixed-compute-data-scale-v2',authority='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016+humancontinue+AstraADOPT_P3A_FIXED_COMPUTE_DATA_SCALE_V1+ADOPT_ONE_BOUNDED_ENGINEERING_PREPARATION_SUCCESSOR',
        stage_caps_s=STAGE_CAPS,total_s=25200,start_wall=successor['start_wall'],inherited_preparation_s=successor['original_preparation_actual_s'],max_worker_sessions=4,
        collection_units=units,dev_roots=devroots,model_order=[dict(size=size,seed=seed,key=str(size)+'_'+str(seed)) for seed in (7101,7102) for size in (24,48)],
        collection_native_caps=NATIVE_CAPS,collection_per_unit_trial_controls=25000,
        scene=old['scene'],per_unit_sweeps=25,per_unit_live_cap=1000,seed_offset=1007101,
        source_qualification_digest=old['digest'],source_qualification_reused=True,
        sampling='conditionequal/episodeequal/legalanchoruniform;separatefixednumpyRNGstreams;step0matchedbyoptimizationseed',
        batch16_microbatch4_accumulate4=True,updates_per_model=5000,total_updates=20000,total_drawn_windows=320000,
        normalization='Commonstate/actionMEANSTDfromnewnestedbase24executedrowsonly;fixedImageNetRGBstats;oncebeforeACTforward',
        primary_gate=dict(shift_average_min_pp=10,each_seed_shift_gt_zero=True,home_each_and_average_min_pp=-5),
        statistics=dict(root_clusters=12,bootstrap_repeats=10000,bootstrap_seed=20102061,CI_cross_zero='DEVELOPMENT_DIRECTION_UNCERTAIN'),
        storage=dict(new_cap_bytes=12*1024**3,raw_cap_bytes=4*1024**3,start_free_bytes=16*1024**3,free_floor_bytes=4*1024**3,
                     checkpoint_temp_bytes=734003200,checkpoint_generations_per_model=2,max_capsule_bytes=650*1024**2),
        training_model_constructors=7,evaluation_model_constructors=4,evaluation_environment_constructors=4,
        evaluation_units=96,evaluation_max_controls=96000,evaluation_physics_cap=4800000,evaluation_render_cap=192384,
        evaluation_reset_cap=96,evaluation_forward_cap=192,evaluation_query_cap=16032,
        no_checkpoint_selection=True,confirmation_pool_opened=False,old_demo_count=0,
        root_independence='Metadata-known disjoint;actualfingerprintscheckedonexecution;globalpretrainingoverlapUNKNOWN',
        source_sha256={str(path):sha(path) for path in sorted(sources)})
    if time.time()-c['start_wall']>=3600:raise RuntimeError('One successor preparation3600s exhausted before scientific launch')
    c['digest']=hashlib.sha256(canonical(c).encode()).hexdigest();write(PLAN/'CONTRACT.json',c)
    write(REPORT/'SOURCE_PREPARATION.json',dict(status='PREPARED_NO_COLLECTION',digest=c['digest'],source_files=len(sources),source_read_s=time.monotonic()-start,preparation_wall_s=time.time()-c['start_wall']))
    return c
