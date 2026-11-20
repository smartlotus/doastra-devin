from pathlib import Path
from .common import ROOT,PLAN,REPORT,JOINTS,OFFSETS,read,sha,digest,write

def prepare():
    if (PLAN/'CONTRACT.json').exists():
        from .common import load_contract
        return load_contract()
    source=Path('C:/Users/28389/Desktop/lerobot/so101-workspace')
    proposal=ROOT/'reports/20261019_l2_qualification_repair_v1'
    prior=read(ROOT/'plans/20261019_d1a_teacher_screen_v2/CONTRACT.json')
    scene=source/'reference/pushT-so100/chernyadev mujoco_menagerie add-so-arm100 trs_so_arm100/human_env.xml'
    xml=scene.parent/'so_arm100_leader.xml'
    paths={p for p in scene.parent.rglob('*') if p.is_file() and p.suffix.lower() in ('.xml','.stl','.obj','.png')}
    paths|={p for p in Path(__file__).parent.glob('*.py')}
    package=source/'envs/so101/Lib/site-packages/mujoco'
    paths|={p for p in package.rglob('*') if p.is_file() and p.suffix.lower() in ('.dll','.pyd')}
    paths|={package/'__init__.py',package/'gl_context.py',source/'envs/so101/python.exe'}
    paths|={ROOT/'scripts/run.ps1',ROOT/'scripts/fte_detach.ps1',ROOT/'scripts/fte_detached_worker.ps1',
        ROOT/'webhelp/PushT_Plan_AI.md',ROOT/'webhelp/PushT_Status.md',
        ROOT/'plans/20261019_l2_qualification_repair/QUALIFICATION_REPAIR_CONTRACT_v2.md',
        proposal/'ROOT_POOL_PROPOSAL.json',proposal/'PROPOSED_STAGE_CAPS_v2.json',
        ROOT/'reports/20261019_l1_route_decision/observed_fk.py',
        ROOT/'reports/20261019_l2_observation_phase_recovery_v1/M1_GATE.json',
        ROOT/'reports/20261019_l1_route_decision/D1_KINEMATIC_PARITY.json',
        ROOT/'reports/20261019_d1a_teacher_screen/FINAL_AUDIT.json',
        ROOT/'operations/q1_sync/entry.ps1',
        source/'work/pushT-so100/src/env_gym_ee.py',source/'work/pushT-so100/src/helper.py',
        source/'envs/so101/Lib/site-packages/mujoco/renderer.py'}
    for p in paths:
        old=prior['inputs'].get(str(p))
        if old and p!=ROOT/'scripts/run.ps1' and sha(p)!=old:raise ValueError('Historical bound source drift: '+str(p))
    root=read(proposal/'ROOT_POOL_PROPOSAL.json');seed=root['technical_seed']
    if seed in {x for rr in root['exclusions'].values() for x in rr}:raise ValueError('Technical root overlap')
    caps=read(proposal/'PROPOSED_STAGE_CAPS_v2.json')['Q1']
    c=dict(schema='q1-sync-implementation-v1',status='PREPARED_NOT_AUTHORIZED',execution_authorized=False,
        authority='User selected PushT_Plan_AI.md: implement and verify code; current separate native authorization not present',
        seed=seed,arms=['U','S'],controls_per_arm=6,offsets_m=OFFSETS.tolist(),joint_names=list(JOINTS),
        scene=str(scene),robot_xml=str(xml),expected_mujoco='3.3.7',timestep=.002,substeps=50,
        raw_reference='Fixed_Jaw body origin',primary_success='site distance<=.015 and body wrapped yaw<=5 degrees, same state',
        caps=dict(wall_s=180,output_bytes=64*1024**2,free_floor_bytes=2*1024**3,calls=dict(model=1,data_or_copy=128,renderer=1,reset_forward=2,
            controls=12,physics=600,renders=64,kinematics=64,camlight=64,teacher=0,neural=0,optimizer=0)),
        proposed_caps_identity=sha(proposal/'PROPOSED_STAGE_CAPS_v2.json'),
        inputs_sha256={str(p):sha(p) for p in sorted(paths)},
        stop='Named/global STOP at completed checkpoint; interrupted Q1 closes INCOMPLETE and has no replay/resume budget',
        no_scientific_promotion=True)
    c['digest']=digest(c);write(PLAN/'CONTRACT.json',c)
    write(REPORT/'PREPARATION.json',dict(status='SOURCE_AND_CAPS_FROZEN_NO_NATIVE_EXECUTION',contract_digest=c['digest'],inputs=len(paths),
        launcher_implemented=True,native_execution_authorized=False,native_execution_performed=False))
    return c
