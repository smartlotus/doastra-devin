"""CPU-only scope/source preparation. No imported model, torch or simulator."""
from pathlib import Path
import hashlib
import time
from .budget import ROOT, PLAN, RUN, REPORT, TOTAL_CAPS, QUALIFICATION_CAPS, read, write
from .packet import canonical


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_contract():
    contract = read(PLAN / 'CONTRACT.json')
    if hashlib.sha256(canonical({key:value for key,value in contract.items() if key!='digest'}).encode()).hexdigest() != contract['digest']:
        raise ValueError('Contract digest differs')
    for path, value in contract['inputs_sha256'].items():
        if sha(path) != value:
            raise ValueError('Prepared input drift: ' + path)
    return contract


def prepare():
    started = time.monotonic()
    if (PLAN/'CONTRACT.json').exists():
        return load_contract()
    source = Path('C:/Users/28389/Desktop/lerobot/so101-workspace')
    pool_path = ROOT/'reports/20261019_l2_qualification_repair_v1/ROOT_POOL_PROPOSAL.json'
    pool = read(pool_path)
    def integers(value):
        if type(value) is int:
            return {value}
        if isinstance(value,dict):
            return set().union(*(integers(item) for item in value.values()))
        if isinstance(value,list):
            return set().union(*(integers(item) for item in value))
        return set()
    exclusion = integers(pool)
    technical, roots = 2036102000, [2036102010,2036102011]
    if any(root in exclusion for root in [technical,*roots]):
        raise ValueError('Declared old or proposed root overlap')
    scene = source/'reference/pushT-so100/chernyadev mujoco_menagerie add-so-arm100 trs_so_arm100/human_env.xml'
    paths = set(Path(__file__).parent.glob('*.py'))
    paths.update([ROOT/'src/spatial/backend.py',ROOT/'src/spatial/core.py',ROOT/'src/spatial/runtime.py',
                  ROOT/'scripts/run.ps1',ROOT/'scripts/fte_detach.ps1',ROOT/'scripts/fte_detached_worker.ps1',
                  ROOT/'research/perception_lifecycle/probe.py',ROOT/'research/shared_cut/gpu.py',
                  ROOT/'research/q1_sync/admission.py',
                  ROOT/'operations/matched_labeler/entry.ps1', pool_path,
                  ROOT/'tests/test_matched_labeler_packet.py', source/'envs/so101/python.exe',
                  source/'work/pushT-so100/src/env_gym_ee.py',source/'work/pushT-so100/src/helper.py',
                  ROOT/'reports/20261020_matched_labeler_qualification_v1/IMPLEMENTATION_SCOPE.md'])
    paths.update(path for path in scene.parent.rglob('*') if path.is_file() and path.suffix.lower() in ('.xml','.stl','.obj','.png'))
    paths.update(path for path in (source/'work/models/so100-pusht-diffusion').iterdir() if path.is_file())
    paths.update(path for path in (source/'work/data/so100-pusht/meta').rglob('*') if path.is_file())
    package = source/'envs/so101/Lib/site-packages'
    paths.update(path for path in (package/'mujoco').rglob('*') if path.is_file() and path.suffix.lower() in ('.dll','.pyd'))
    paths.update([package/'mujoco/__init__.py',package/'mujoco/renderer.py',
                  package/'lerobot/policies/diffusion/modeling_diffusion.py',
                  package/'diffusers/schedulers/scheduling_ddpm.py',
                  package/'lerobot/processor/pipeline.py'])
    paths.update([package/'lerobot/processor/normalize_processor.py',
                  package/'lerobot/policies/utils.py',package/'lerobot/utils/utils.py'])
    hashes = {str(path):sha(path) for path in sorted(paths)}
    c = dict(schema='matched-labeler-qualification-v1', scientific_prefixes_enabled=False,
        authority='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016 and latest human continue-plan request; Astra ADOPT_PREPARE_MATCHED_LABELER_QUALIFICATION_V1 supplies science scope only',
        technical_seed=technical, prospective_scientific_roots=roots,
        root_exclusion_scope='Declared metadata and reserved proposal roots only; initial-state fingerprints require future native data; teacher pretraining overlap UNKNOWN',
        parent_caps=TOTAL_CAPS, qualification_caps=QUALIFICATION_CAPS,
        qualification_wall_s=590, reserved_preparation_audit_allowance_s=10,
        parent_wall_s=4200, output_cap_bytes=1024**3, disk_floor_bytes=2*1024**3,
        seed_offset=1007101, scene=str(scene),
        source_preparation_wall_s=time.monotonic()-started,
        thresholds=dict(distance_m=.015,yaw_deg=5), inference=dict(observations=2,cameras=2,joints=5,horizon=16,served_start=1,served_count=6,DDPM_steps=100),
        qualification=dict(reference_live=6,restored_live=6,trial_controls_per_path=6,trial_paths=2,
            extra_queued_select_without_physics=1,initial_empty_queue_packet=True,after_one_nonempty_queue_packet=True,
            random_sampling_reference='Two separately generated chunks from same restored RNG; no fixed-noise bypass',
            comparisons='Exact arrays for native integration, actual RGB, raw16, served6, actual actions, queue/scheduler/processor and RNG; no relaxed tolerances'),
        no_replay=True, no_training=True, no_scientific_prefix_in_this_worker=True,
        implicit_calls='Backend constructor creates one model/data/renderer and metadata; no env reset. Teacher constructor performs one get_output_shape CNN dry-run, counted separately. Reset path calls env.reset forward+RGB then backend forward+RGB. C-internal model compilation operations are not Python forward calls; charged constructor/wall budget covers them.',
        inputs_sha256=hashes)
    if c['source_preparation_wall_s']>5:
        raise RuntimeError('Preparation exceeds fixed five-second reservation; revise before any native launch')
    c['digest']=hashlib.sha256(canonical(c).encode()).hexdigest()
    write(PLAN/'CONTRACT.json',c)
    write(REPORT/'SOURCE_PREPARATION.json',dict(status='PREPARED_NO_NATIVE',digest=c['digest'],inputs=len(hashes),wall_s=time.monotonic()-started))
    return c
