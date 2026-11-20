"""New finite one-root scope; prior partial run is never resumed or pooled."""
from pathlib import Path
import hashlib
import time
from research.matched_labeler.packet import canonical
from research.matched_labeler.budget import read
from research.bounded_evidence_io import write_json as write
from .rules import ROOTS,registered_prefixes

ROOT=Path(__file__).resolve().parents[2]
PLAN=ROOT/'plans/20261020_single_root_labeler_v1'
RUN=ROOT/'runs/single_root_labeler_20261020_v1'
REPORT=ROOT/'reports/20261020_single_root_labeler_v1'
CALL_CAPS=dict(live_controls=1040,live_physics=52000,trial_controls=82368,trial_physics=4118400,
    generations=154,denoising_steps=15400,renders=2600,environment_constructors=1,model_constructors=1,
    data_constructors=1,renderer_constructors=1,resets=2,packet_restores=2,packet_captures=1,
    explicit_forward=4,teacher_loads=1,constructor_cnn_shape_forwards=1,action_calls=920,
    cnn_forwards=154,unet_forwards=15400,torch_randn_calls=15400,scheduler_set_timesteps=154,
    processor_forward_calls=1840,scene_updates=2600,native_copies=192,native_data_decodes=2,
    planning_sweeps=4,candidate_attempts=192,optimizer_updates=0)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_contract():
    c=read(PLAN/'CONTRACT.json')
    if hashlib.sha256(canonical({k:v for k,v in c.items() if k!='digest'}).encode()).hexdigest()!=c['digest']:raise ValueError('Single-root source contract differs')
    for path,value in c['inputs_sha256'].items():
        if sha(path)!=value:raise ValueError('New frozen input differs: '+path)
    return c


def prepare():
    started=time.monotonic()
    if (PLAN/'CONTRACT.json').exists():return load_contract()
    prior=read(ROOT/'plans/20261020_matched_labeler_science_v1/CONTRACT.json')
    terminal=read(ROOT/'reports/20261020_matched_labeler_science_v1/TECHNICAL_CLOSEOUT_AUDIT.json')
    if terminal['scientific_status']!='INCOMPLETE_TECHNICAL_NO_REPLAY':raise ValueError('Prior lineage must stay technically closed')
    if any(str(root)+'|'+name not in terminal['not_run_prefixes'] for root in ROOTS for name in ('home','target_x_p030')):
        raise ValueError('New root is no longer verified NOT_RUN in prior lineage')
    paths={Path(p) for p in prior['inputs_sha256'] if str(p)!=str(ROOT/'scripts/run.ps1')}
    paths.update(Path(__file__).parent.glob('*.py'))
    paths.update([ROOT/'research/bounded_evidence_io.py',ROOT/'research/transactional_call_ledger.py',
        ROOT/'scripts/run.ps1',ROOT/'operations/single_root_labeler/entry.ps1',
        ROOT/'tests/test_single_root_labeler.py',REPORT/'EXECUTION_DESIGN.md',
        ROOT/'reports/20261020_science_io_repair_v1/FINAL_CPU_ACCEPTANCE.json',
        ROOT/'reports/20261020_science_io_repair_v1/WINDOWS_NATIVE_ACCEPTANCE.json',
        ROOT/'reports/20261020_matched_labeler_science_v1/TECHNICAL_CLOSEOUT_AUDIT.json'])
    # Parent source algorithms and packet/native mechanics are retained byte-for-byte.
    for path in paths:
        expected=prior['inputs_sha256'].get(str(path))
        if path==ROOT/'scripts/run.ps1':
            before=REPORT/'run.ps1.before';line=b"  $Allowed += 'research.single_root_labeler.cli'"
            if sha(before)!=expected or path.read_bytes().replace(line+b'\r\n',b'').replace(line+b'\n',b'').splitlines()!=before.read_bytes().splitlines():
                raise ValueError('Newsharedentrychangesbeyondexplicitwhitelist')
            continue
        if expected and sha(path)!=expected:raise ValueError('Prior frozen core drift before reuse: '+str(path))
    parent_bytes=sum(p.stat().st_size for folder in ['runs/matched_labeler_science_20261020_v1','runs/matched_labeler_qualification_20261020_v2'] for p in (ROOT/folder).rglob('*') if p.is_file())
    c=dict(schema='single-root-labeler-v1',root=2036102011,roots=list(ROOTS),prefixes=registered_prefixes(),
        authority='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016+latesthumancontinue;AstraADOPT_SINGLE_UNOPENED_ROOT_LABELER_WITNESS_V1',
        rationale='Originally preregistered root verified NOT_RUN; do not repeat unknown root2036102010 or pool its success',
        call_caps=CALL_CAPS,seed_offset=1007101,worker_compute_wall_cap_s=1340,
        native_supervision_wall_s=1380,preparation_cap_s=300,audit_cap_s=120,total_new_cap_s=1800,
        output_cap_bytes=512*1024**2,cumulative_output_cap_bytes=1024**3,parent_retained_bytes=parent_bytes,disk_floor_bytes=2*1024**3,
        historical_costs=dict(qualification_reservation_s=600,closed_science_supervisor_s=326.125,
            closed_science_charged=terminal['actual_charged'],IO_test_timing='separate exact receipts; fullcodingactive timeUNKNOWN,not imputed'),
        precharge_generation=dict(generations=1,cnn_forwards=1,unet_forwards=100,torch_randn_calls=100,denoising_steps=100,scheduler_set_timesteps=1),
        controls='Eachstep durable transaction before physics,immutable fullstate/RGB/action unit +previoushash beforecommit;unknownneverreplayed',
        primitive_rule=prior['primitive_rule'],per_prefix_controls=400,per_branch_controls=120,absolute_horizon=1000,
        selection=prior['selection'],controller_order=['teacher','primitive'],
        no_retry=True,no_training=True,initial_fingerprint='newroot and samehome/X+30 initials checked; oldrootprovenance not pooled',
        inputs_sha256={str(p):sha(p) for p in sorted(paths)})
    if time.monotonic()-started>30:raise RuntimeError('Sourcefreeze preparation timed bound exceeded')
    c['digest']=hashlib.sha256(canonical(c).encode()).hexdigest();write(PLAN/'CONTRACT.json',c)
    write(REPORT/'SOURCE_PREPARATION.json',dict(status='PREPARED_NO_NATIVE',digest=c['digest'],wall_s=time.monotonic()-started,sources=len(paths)))
    return c
