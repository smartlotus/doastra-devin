"""One finite four-unit standard-reset screen; pretraining/global independence unknown."""
from pathlib import Path
import hashlib
import time
from research.matched_labeler.packet import canonical
from research.matched_labeler.budget import read
from research.bounded_evidence_io import write_json as write

ROOT=Path(__file__).resolve().parents[2]
PLAN=ROOT/'plans/20261020_standard_reset_labeler_v2a'
RUN=ROOT/'runs/standard_reset_labeler_20261020_v2a'
REPORT=ROOT/'reports/20261020_standard_reset_labeler_v2'
CAPS=dict(live_controls=4006,live_physics=200300,replay_controls=4006,replay_physics=200300,
    trial_controls=100006,trial_physics=5000300,candidates=4800,candidate_restores=4800,
    replay_initial_restores=5,engineering_restores=4,scientific_reset=4,replay_reset=5,engineering_reset=1,
    model_constructors=1,data_constructors=2,renderer_constructors=1,renders=8016,forward_calls=10,
    sweeps=100,teacher_calls=0,neural_calls=0,optimizer_updates=0)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_contract():
    c=read(PLAN/'CONTRACT.json')
    if hashlib.sha256(canonical({k:v for k,v in c.items() if k!='digest'}).encode()).hexdigest()!=c['digest']:raise ValueError('Contract digest drift')
    for path,value in c['source_sha256'].items():
        if sha(path)!=value:raise ValueError('Frozen standardreset input drift: '+path)
    return c


def prepare():
    started=time.monotonic()
    if (PLAN/'CONTRACT.json').exists():return load_contract()
    source=Path('C:/Users/28389/Desktop/lerobot/so101-workspace')
    prior=read(ROOT/'plans/20261020_single_root_labeler_v1/CONTRACT.json')
    roots=[2036102030,2036102031];technical=2036102029
    excluded=set(prior['roots'])|{2036102000,2036102010}|set(read(ROOT/'reports/20261019_l2_qualification_repair_v1/ROOT_POOL_PROPOSAL.json')['teacher_development_roots'])
    if any(root in excluded for root in [technical,*roots]):raise ValueError('Declared pool overlap')
    paths=set(Path(__file__).parent.glob('*.py'))
    paths.update([ROOT/'src/spatial/expert.py',ROOT/'src/spatial/core.py',ROOT/'src/spatial/runtime.py',
        ROOT/'research/privileged_native_cut/geometry.py',ROOT/'research/bounded_evidence_io.py',
        ROOT/'research/transactional_call_ledger.py',ROOT/'research/matched_labeler/packet.py',
        ROOT/'scripts/run.ps1',ROOT/'scripts/fte_detach.ps1',ROOT/'scripts/fte_detached_worker.ps1',
        ROOT/'operations/standard_reset_labeler/entry.ps1',ROOT/'tests/test_standard_reset_labeler.py',
        ROOT/'research/q1_sync/admission.py',REPORT/'EXECUTION_DESIGN.md',source/'envs/so101/python.exe',
        source/'envs/so101/Lib/site-packages/mujoco/mujoco.dll',
        ROOT/'reports/20261020_supervision_scope_decision_v1/FINAL_DECISION_INPUT.md'])
    scene=source/'reference/pushT-so100/chernyadev mujoco_menagerie add-so-arm100 trs_so_arm100/human_env.xml'
    paths.update(path for path in scene.parent.rglob('*') if path.is_file() and path.suffix.lower() in ('.xml','.stl','.obj','.png'))
    package=source/'envs/so101/Lib/site-packages/mujoco'
    paths.update(path for path in package.rglob('*') if path.is_file() and path.suffix.lower() in ('.dll','.pyd'))
    paths.update([package/'__init__.py',package/'renderer.py',package/'include/mujoco/mujoco.h'])
    units=[dict(key=str(root)+'|'+name,root=root,condition=name,delta=delta) for root in roots for name,delta in [('home',[0.,0.]),('target_x_p030',[.03,0.])]]
    c=dict(schema='standard-reset-labeler-v1',roots=roots,technical_seed=technical,units=units,scene=str(scene),caps=CAPS,
        authority='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016+latesthumancontinue;Astra ADOPT_BOUNDED_STANDARD_RESET_LABELER_QUALIFICATION_V1',
        per_unit_live_cap=1000,per_unit_sweeps=25,candidates_per_sweep=48,path_cap=429,
        per_unit_task='First simultaneous distance<=15mm and wrappedyaw<=5deg; hold subsequent10actualcontrolskeepinglastmocap;firstholdfailurestop;latehitkeepfirsthitbutlabelincompletewithin1000',
        replay='Reuse originalstandardreset fields/RNG into persistenttrial; numericreplayeveryaction,noimages;1e-6 per qpos(rad/m),qvel(rad/s/m/s),mocap(m),ctrl(native),bodyXY(m),distance(m),yaw(deg);time1e-12s; taskbooleanexact',
        reuse='Official C mj_copyData into persistentownedMjData using documentedversioned _address; no visualizationcopy or freshnativeallocation. Actual6stepqualification in samebudget before science.',
        qualification=dict(live=6,trial=6,replay=6,renders=8),
        preparation_qualification_cap_s=100,science_cap_s=1750,audit_cap_s=180,total_cap_s=2400,
        worker_supervision_cap_s=1855,worker_self_cap_s=1840,
        inherited_preparation_s=355.7214379310608,v2_preparation_start_unix=read(REPORT/'START_CLOCK.json')['wall_unix'],
        qualification_remaining_s=min(60,max(0,100-(time.time()-read(REPORT/'START_CLOCK.json')['wall_unix']))),
        historical_costs=dict(qualification_reservation_s=600,old_science_supervisor_s=326.125,
            single_root_supervisor_s=1155.328,IO_compute='Exactreceiptsretained;unmeasuredoldcodingUNKNOWN'),
        output_cap_bytes=2*1024**3,start_free_bytes=4*1024**3,free_floor_bytes=2*1024**3,
        root_independence='Preselected declared metadata disjointonly; actualinitialfingerprintsandoldpoolcollisionchecked; teacherpretrainingglobaloverlapUNKNOWN',
        no_retries=True,no_training=True,source_sha256={str(path):sha(path) for path in sorted(paths)})
    if time.monotonic()-started>30:raise RuntimeError('Preparation source-read budget exceeded')
    c['digest']=hashlib.sha256(canonical(c).encode()).hexdigest();write(PLAN/'CONTRACT.json',c)
    write(REPORT/(PLAN.name+'_SOURCE_PREPARATION.json'),dict(status='PREPARED_NO_NATIVE',digest=c['digest'],wall_s=time.monotonic()-started,inputs=len(paths)))
    return c
