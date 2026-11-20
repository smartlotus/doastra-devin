"""Freeze and operate one CPU action-only observation recovery, without replay."""
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'motion_readout_cpu'))
import cpu_entry as launcher

ROOT, base = launcher.ROOT, launcher.base
WORK = ROOT/'.runtime/ab_b_local_20261110/recovery_observations_cpu_002'
REF = 'lotus30/doastra-ab-b-recovery-rgb-cpu-20261115-002'
CAP = 48*1024**2


def require(condition, message):
    if not condition:
        raise ValueError(message)


def original():
    module = importlib.util.spec_from_file_location('recovery_source_entry', HERE.parent/'long_block_correction/entry.py')
    parent = importlib.util.module_from_spec(module)
    module.loader.exec_module(parent)
    old, source, book, compact = parent.original()
    inherited, modules, lock, _ = parent.template(book, old)
    require({name: sha256(text.encode()).hexdigest() for name, text in inherited.items()} == {
        'a02_cloud_native.py': '91dd394779887b5a9283bfe30c8ce48969a3cd752b7a78c6119ed7349d5b9e96',
        'a02_cloud_runtime.py': '923717d5e0b528bfd43b59f3aa01bbd9af4600989092310deaa6bf49e3bfe0b8'},
        'accepted original native setup bytes changed')
    source['compute'] = base.read(parent.OLD/'shard_01/ARCHIVE_ACCEPTANCE.json')['compute']
    text = dict(inherited)
    text['cloud_runtime.py'] = (HERE/'cloud_runtime_002.py').read_text(encoding='utf-8')
    text['ab_b/__init__.py'] = ''
    text['ab_b/recovery_replay.py'] = (HERE/'replay_002.py').read_text(encoding='utf-8')
    for name in ('native_state.py', 'serving.py'):
        code = (HERE.parents[3]/'research/ab_b'/name).read_text(encoding='utf-8')
        require(code == modules[name], 'original native-state/observation codec changed')
        text['ab_b/'+name] = code
    environment = {key: old[key] for key in ('teacher_manifest_sha256', 'teacher_sha256',
        'environment_manifest_sha256', 'native_environment', 'native_packet', 'mujoco_library_sha256',
        'so100_files', 'render_vendor', 'min_free_bytes')}
    environment['native_lock_function'] = lock
    evidence = parent.six_control_evidence()
    return old, source, compact, text, environment, evidence


def configure():
    launcher.HERE, launcher.RUNTIME = HERE, WORK
    launcher.configure()


def freeze():
    require(not WORK.exists() and not any(p.exists() for p in (ROOT/'STOP', WORK.parent/'STOP')),
            'existing recovery identity or STOP requires reconciliation')
    old, source, compact, text, environment, six = original()
    for name, code in text.items():
        compile(code, name, 'exec')
    verification = base.read(HERE/'REPAIR_VERIFICATION_002.json')
    require(verification['status'] == 'SYNTHETIC_REPLAY_AND_CLOUD_RUNTIME_PASS'
            and verification['source_hashes'] == {name: sha256(code.encode()).hexdigest() for name, code in text.items()},
            'reviewed replay/runtime tests must cover exact source bytes')
    limits = dict(controls=2140, physics_steps=107000, resets=4, restores=4,
                  teacher_queries=0, teacher_nfe=0, teacher_preparation_nfe=0, fte_queries=0, optimizer_updates=0)
    spec = dict(schema='ab-b-recovered-teacher-observations-cpu-frozen-v1', execution_enabled=True,
        authorization_source='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016 and explicit B resumption2026-11-14',
        compiled_utc=datetime.now(timezone.utc).isoformat(), cloud_ref=REF,
        question='Can all missing teacher-visited input histories be recovered with exact original per-control proofs?',
        scope='Opened outcome-selected development cuts; retain three original successes and one timeout; no new behavior claim.',
        sources=old['sources'], kernel_sources=[source['kernel_source']], B01_acceptance=old['B01_acceptance'],
        recovery_source=source, roots=old['roots'], environment=environment, first_h6_evidence=six,
        original_cells=[{k: row[k] for k in ('root_id', 'cut_sha256', 'cut_input_sha256', 'trace_sha256',
                        'teacher_status', 'teacher_last_control', 'fte_replay_status')} for row in compact['episodes']],
        sources_sha256={name: sha256(code.encode()).hexdigest() for name, code in text.items()},
        plan=base.proof(HERE/'REPAIR_PLAN_002.md'), verification=base.proof(HERE/'REPAIR_VERIFICATION_002.json'),
        eligibility={name: base.proof(HERE.parent/name) for name in
                     ('RECOVERY_SUPERVISION_ELIGIBILITY_001.json', 'RECOVERY_SUPERVISION_ELIGIBILITY_001.md')},
        action_bounds_m=old['action_bounds_m'], limits=limits, output_cap_bytes=CAP,
        archived_queries=358, full_windows_by_root=[49, 99, 129, 77], terminal_partial_controls=[3, 4, 5, 4],
        source_expanded_bytes_cap=96*1024**2, paired_image_array_bytes_cap=256*1024**2,
        enable_gpu=False, enable_tpu=False, enable_internet=False, automatic_replay=False,
        shards=[dict(id=1, active_seconds=694, lease_seconds=1200, archive_cap_bytes=CAP, limits=limits)],
        timing_projection=dict(measured_render_seconds=53.304, measured_frames=484, projected_frames=2144,
            safety_multiplier=2, setup_allowance_seconds=180, finalization_allowance_seconds=60,
            projected_seconds=53.304/484*2144*2+240, physics_and_provider_uncertain=True),
        decision_rule=dict(complete='OBSERVATIONS_RECOVERED_NOT_TRAINING_ADMITTED',
            mismatch='STOP_FIRST_MISMATCH_RETAIN_ATTEMPTS_AND_COMPLETE_ROOTS',
            partial='INCOMPLETE_NO_AUTOMATIC_REPLAY', new_teacher_queries=0, optimizer_updates=0),
        stop_conditions=['Any source, cut, clock, physical, observation or integration mismatch',
            'Scoped STOP or900active seconds; at most60seconds finalization inside1200providerlease',
            'Output48MiB; no partial-window padding, source filtering, budget reset or new inference'])
    prior = ROOT/'.runtime/ab_b_local_20261110/recovery_observations_cpu_001'
    accepted = base.read(prior/'shard_01/ARCHIVE_ACCEPTANCE.json')
    compact_path = prior/'shard_01/drive_relay/AB_B_B02A_RESULT.json'
    failed = base.read(compact_path)
    require(accepted['provider_readback'] == 'FULL_BYTE_SHA256_PASS'
            and accepted['compute']['kernel_id'] == 145166819 and accepted['compute']['version'] == 1
            and accepted['compact_result'] == base.proof(compact_path)
            and failed['status'] == 'INCOMPLETE' and failed['active_seconds'] == 205.88772982900002
            and failed['failure']['message'] == 'cut NPZ expansion or paths differ'
            and all(not any(failed[key].values()) for key in ('counts', 'returned_counts', 'attempted_counts')),
            'prior zero-native failed attempt/cost must remain accepted and charged')
    spec['technical_repair'] = dict(prior_contract_id=failed['contract_id'], prior_compute=accepted['compute'],
        failure_compact=base.proof(compact_path), failure_acceptance=base.proof(prior/'shard_01/ARCHIVE_ACCEPTANCE.json'),
        source_capacity_witness=base.proof(HERE/'SOURCE_CUT_CAPACITY_WITNESS_001.json'),
        prior_active_seconds=failed['active_seconds'], current_active_seconds_cap=694,
        cumulative_active_seconds_cap=900, projected_cumulative_ceiling=failed['active_seconds']+694,
        original_native_work_cap_unchanged=True, original_native_work_spent=0,
        changes=['CUTexpanded guard8to24MiB; allfields/hashes/physics unchanged',
                 'Disposable cloudruntime cleanup bounded20seconds within60finalization; outputs retained outside'],
        scientific_replay=False)
    spec['timing_projection'] = dict(measured_failed_setup_and_admission_seconds=failed['active_seconds'],
        measured_render_seconds=53.304, measured_frames=484, projected_frames=2144, safety_multiplier=2,
        projected_active_seconds=failed['active_seconds']+53.304/484*2144*2,
        finalization_seconds_cap=60, runtime_cleanup_seconds_cap=20, physics_and_provider_uncertain=True)
    require(spec['technical_repair']['projected_cumulative_ceiling'] <= 900
            and spec['timing_projection']['projected_active_seconds'] <= 694,
            'remaining cumulative budget cannot admit the bounded technical attempt')
    body = launcher.canonical(spec)
    require(len(body) < 48*1024, 'recovery contract exceeds existing relay scope')
    spec['contract_id'] = sha256(body).hexdigest()
    WORK.mkdir()
    base.write(WORK/'CONTRACT_FROZEN.json', spec)
    return dict(status='RECOVERY_FROZEN_NOT_SUBMITTED', contract_id=spec['contract_id'], bytes=len(body))


def load():
    spec = base.read(WORK/'CONTRACT_FROZEN.json')
    old, source, compact, text, environment, six = original()
    require(sha256(launcher.canonical({k: v for k, v in spec.items() if k != 'contract_id'})).hexdigest()
            == spec['contract_id'] and spec['cloud_ref'] == REF, 'frozen recovery contract differs')
    require(spec['sources_sha256'] == {name: sha256(code.encode()).hexdigest() for name, code in text.items()}
            and spec['recovery_source'] == source and spec['environment'] == environment
            and spec['first_h6_evidence'] == six and spec['roots'] == old['roots']
            and spec['plan'] == base.proof(HERE/'REPAIR_PLAN_002.md')
            and spec['verification'] == base.proof(HERE/'REPAIR_VERIFICATION_002.json'), 'frozen recovery sources differ')
    return spec, text


def prepare(spec, text):
    target = WORK/'shard_01'
    require(not target.exists(), 'preserve existing recovery notebook preparation')
    latest = (datetime.now(timezone.utc)+timedelta(hours=3)).isoformat()
    runtime = dict(spec, latest_compute_start_utc=latest, active_shard=1)
    code = (f'SOURCES = {text!r}\nimport os\n'
            "os.environ['CUDA_VISIBLE_DEVICES']=''\nos.environ['OMP_NUM_THREADS']='2'\n"
            "os.environ['MKL_NUM_THREADS']='2'\n"
            "namespace={'__name__':'frozen_recovery_runtime'}\n"
            "exec(compile(SOURCES['cloud_runtime.py'],'frozen-recovery-runtime','exec'),namespace)\n"
            f"namespace['notebook_main']({runtime!r},SOURCES)\n")
    compile(code, 'recovery-cpu-notebook', 'exec')
    target.mkdir()
    base.write(target/'notebook.ipynb', dict(nbformat=4, nbformat_minor=5, metadata=launcher.notebook_metadata(),
        cells=[dict(cell_type='code', id='recovery-rgb-cpu', execution_count=None, outputs=[], metadata={}, source=code.splitlines(True))]))
    prepared = dict(contract_id=spec['contract_id'], shard=1, ref=REF, notebook=base.proof(target/'notebook.ipynb'),
        sources=spec['sources'], kernel_sources=spec['kernel_sources'], latest_compute_start_utc=latest, automatic_replay=False)
    base.write(target/'SHARD_PREPARED.json', prepared)
    return prepared


def operation(name):
    configure()
    if name == 'freeze':
        return freeze()
    spec, text = load()
    if name == 'prepare':
        return prepare(spec, text)
    if name == 'bind-relay':
        return base.transport.bind_relay(ROOT, spec, WORK, 'e74fae5602e6261253e4d8cd6471a60b20ebe5e9')
    relay = base.transport.relay_module(ROOT)
    with relay.writer(WORK/'control_shard_01'):
        if name == 'submit':
            try:
                return launcher.submit(spec)
            except Exception as error:
                path = WORK/'shard_01/SAVE_ERROR.json'
                if not path.exists():
                    base.write(path, dict(error_type=type(error).__name__,
                        http_status=getattr(getattr(error, 'response', None), 'status_code', None),
                        observed_utc=datetime.now(timezone.utc).isoformat(), automatic_replay=False))
                raise
        if name == 'publish':
            return base.transport.publish_shard(ROOT, spec, 1, WORK/'shard_01', True)
        if not (WORK/'shard_01/drive_relay/TRANSFER_ATTEMPT.json').exists():
            sys.path.insert(0, str(HERE.parent))
            import watch_formal
            return watch_formal.read_once(WORK/'shard_01')
        return base.transport.observe_shard(ROOT, spec, 1, WORK/'shard_01')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=('freeze', 'prepare', 'bind-relay', 'submit', 'publish', 'observe'))
    try:
        print(json.dumps(operation(parser.parse_args().operation), indent=2))
    except Exception as error:
        print(json.dumps(dict(error_type=type(error).__name__, safe_detail=str(error) if isinstance(error, ValueError) else None)))
        raise SystemExit(1)
