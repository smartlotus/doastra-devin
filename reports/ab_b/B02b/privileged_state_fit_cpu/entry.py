"""One matched-control CPU diagnostic with privileged same-clock inputs."""
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'motion_readout_cpu'))
import cpu_entry as launcher

ROOT, TASK, base = launcher.ROOT, launcher.TASK, launcher.base
WORK = ROOT / '.runtime/ab_b_local_20261110/privileged_state_fit_cpu_001'
REF = 'lotus30/doastra-ab-b-state-oracle-cpu-20261115-001'
CONTROL = HERE.parent / 'rgb_context_fit_cpu'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sources():
    original = base.read(CONTROL / 'CONTRACT_FROZEN.json')
    for name in ('head.py', 'worker.py'):
        require(base.proof(CONTROL / name)['sha256'] == original['sources_sha256'][name], 'accepted common source changed')
    return {'head.py': (CONTROL / 'head.py').read_text(encoding='utf-8'),
            'rgb_worker.py': (CONTROL / 'worker.py').read_text(encoding='utf-8'),
            'oracle_worker.py': (HERE / 'worker.py').read_text(encoding='utf-8')}


def configure():
    launcher.HERE, launcher.RUNTIME = HERE, WORK
    launcher.configure()


def controls():
    compact_path, accepted_path = CONTROL / 'cloud001/AB_B_B02A_RESULT.json', CONTROL / 'cloud001/ARCHIVE_ACCEPTANCE.json'
    compact, accepted = base.read(compact_path), base.read(accepted_path)
    require(accepted['provider_readback'] == accepted['uploaded']['provider_readback'] == 'FULL_BYTE_SHA256_PASS'
            and compact['status'] == 'COMPLETE' and compact['failure'] is compact['pending'] is None
            and compact['contract_id'] == accepted['contract_id']
            and accepted['compact_result'] == base.proof(compact_path)
            and accepted['compute']['kernel_id'] == 145157970 and accepted['compute']['version'] == 1
            and all(accepted['uploaded'][key] == compact['archive'][key] for key in ('bytes', 'sha256')),
            'original accepted CPU control differs')
    rows = [dict(seed=row['seed'], parameters=row['parameters'],
                 initial={part: row['initial'][part] for part in ('train', 'validation')},
                 final={part: row['final'][part] for part in ('train', 'validation')},
                 sampler_batches_sha256=row['training']['sampler_batches_sha256'])
            for row in compact['endpoints'] if row['arm'] == 'BASE']
    require(len(rows) == 2 and {row['seed'] for row in rows} == {954111001, 954111002}, 'accepted BASE roster differs')
    return dict(contract_id=compact['contract_id'], torch_version=compact['torch_version'],
                numpy_version=compact['numpy_version'], compact=base.proof(compact_path),
                acceptance=base.proof(accepted_path), compute=accepted['compute'], endpoints=rows), compact


def freeze():
    require(not (WORK / 'CONTRACT_FROZEN.json').exists(), 'preserve original privileged fit contract')
    require(not any(p.exists() for p in (ROOT / 'STOP', WORK.parent / 'STOP', WORK / 'STOP')), 'STOP present')
    index, packet = base.read(WORK / 'INPUT_INDEX_001.json'), base.read(WORK / 'PACKET_001.json')
    audit_path = HERE.parent / 'privileged_state_audit_cpu/AUDIT_001.json'
    require(index['status'] == 'PRIVATE_VERSION1_INDEX_VERIFIED' and index['private'] is True
            and packet['privileged_information'] is True and packet['deployment_information_admitted'] is False
            and packet['audit'] == base.proof(audit_path)
            and packet['plan'] == base.proof(HERE / 'PLAN_001.md')
            and packet['packet'] == index['files']['RGB_CONTEXT_INPUT.npz']
            == base.proof(WORK / 'input/RGB_CONTEXT_INPUT.npz'), 'audited private input binding differs')
    control, old = controls()
    previous = base.read(CONTROL / 'CONTRACT_FROZEN.json')
    expected_prefix = base.read(CONTROL / 'PACKET_001.json')['tensor_sha256']['baseline']
    require(packet['original_condition_prefix']['sha256'] == expected_prefix, 'original266input prefix differs')
    text = sources()
    for name, code in text.items():
        compile(code, name, 'exec')
    projection = old['elapsed_seconds']/2*3+60
    require(projection <= 240, 'accepted comparable-dose projection exceeds new cap')
    spec = dict(schema='ab-b-privileged-state-fit-frozen-v1', execution_enabled=True,
        authorization_source='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016 and B resumption2026-11-14',
        purpose='Offline privileged task-pose upper reference; not deployment or new-method admission',
        compiled_utc=datetime.now(timezone.utc).isoformat(), cloud_ref=REF,
        sources=[index['dataset_ref']], kernel_sources=[], B01_acceptance=previous['B01_acceptance'],
        input_packet=packet['packet'], input_arrays=packet['arrays'], input_preparation=base.proof(WORK / 'PACKET_001.json'),
        privileged_state_audit=base.proof(audit_path), matched_control=control,
        privileged_information=True, deployment_information_admitted=False,
        plan=base.proof(HERE / 'PLAN_001.md'),
        sources_sha256={name: sha256(code.encode()).hexdigest() for name, code in text.items()},
        seeds=[954111001, 954111002], arms=['ORACLE_STATE'],
        limits=dict(controls=0, physics_steps=0, teacher_queries=0, teacher_nfe=0, fte_queries=0,
                    resets=0, optimizer_updates=2000, presentations=32000),
        optimizer=previous['optimizer'],
        decision_rule=dict(endpoint=1000, each_seed_validation_ratio_max=.95, each_seed_train_ratio_max=1.05,
                           train_and_validation_improve_from_initial=True,
                           positive='PRIVILEGED_STATE_FIT_SIGNAL_ONLY', otherwise='CLOSE_THIS_PRIVILEGED_STATE_FIT_RECIPE'),
        enable_gpu=False, enable_tpu=False, enable_internet=False,
        shards=[dict(id=1, active_seconds=240, lease_seconds=600, archive_cap_bytes=16*1024**2)],
        timing_projection=dict(previous4000_update_seconds=old['elapsed_seconds'], dose_fraction=.5,
                               multiplier=3, allowance_seconds=60, projected_seconds=projection),
        stop_conditions=['Source/input/version/initial control parity mismatch before updates',
                         '240active seconds or scoped STOP before next attempt',
                         'Keep incomplete/negative results; no automatic replay or additional control fitting'],
        automatic_replay=False)
    spec['contract_id'] = sha256(launcher.canonical(spec)).hexdigest()
    base.write(WORK / 'CONTRACT_FROZEN.json', spec)
    return dict(status='PRIVILEGED_CPU_FIT_FROZEN', contract_id=spec['contract_id'], projected_seconds=projection)


def load():
    spec = base.read(WORK / 'CONTRACT_FROZEN.json')
    require(sha256(launcher.canonical({k: v for k, v in spec.items() if k != 'contract_id'})).hexdigest()
            == spec['contract_id'], 'privileged frozen digest differs')
    require(spec['sources_sha256'] == {name: sha256(code.encode()).hexdigest() for name, code in sources().items()}
            and spec['plan'] == base.proof(HERE / 'PLAN_001.md') and spec['matched_control'] == controls()[0],
            'frozen privileged programs/control changed')
    return spec


def prepare(spec):
    target = WORK / 'shard_01'
    require(not target.exists(), 'preserve original notebook preparation')
    latest = (datetime.now(timezone.utc)+timedelta(hours=3)).isoformat()
    runtime = dict(spec, latest_compute_start_utc=latest, active_shard=1)
    code = (f'SOURCES = {sources()!r}\nimport os, sys\nfrom pathlib import Path\n'
            "os.environ['CUDA_VISIBLE_DEVICES'] = ''\nos.environ['OMP_NUM_THREADS'] = '2'\nos.environ['MKL_NUM_THREADS'] = '2'\n"
            "module_root = Path('/kaggle/working/PRIVILEGED_STATE_CODE')\nmodule_root.mkdir(exist_ok=False)\n"
            "for name, source in SOURCES.items():\n    with (module_root/name).open('x', encoding='utf-8', newline='\\n') as out:\n        out.write(source)\n"
            'sys.path.insert(0, str(module_root))\nfrom oracle_worker import cloud_job\n'
            f'cloud_job({runtime!r})\n')
    compile(code, 'privileged-state-notebook', 'exec')
    target.mkdir()
    base.write(target/'notebook.ipynb', dict(nbformat=4, nbformat_minor=5, metadata=launcher.notebook_metadata(),
        cells=[dict(cell_type='code', id='privileged-state-cpu-fit', execution_count=None, outputs=[], metadata={},
                    source=code.splitlines(True))]))
    prepared = dict(contract_id=spec['contract_id'], shard=1, ref=REF, notebook=base.proof(target/'notebook.ipynb'),
                    sources=spec['sources'], kernel_sources=[], latest_compute_start_utc=latest, automatic_replay=False)
    base.write(target/'SHARD_PREPARED.json', prepared)
    return prepared


def operation(name):
    configure()
    if name == 'freeze':
        return freeze()
    spec = load()
    if name == 'prepare':
        return prepare(spec)
    if name == 'bind-relay':
        return base.transport.bind_relay(ROOT, spec, WORK, 'e74fae5602e6261253e4d8cd6471a60b20ebe5e9')
    relay = base.transport.relay_module(ROOT)
    with relay.writer(WORK/'control_shard_01'):
        if name == 'submit':
            return launcher.submit(spec)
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
        print(json.dumps(dict(error_type=type(error).__name__, safe_detail=str(error)
                             if isinstance(error, ValueError) or type(error).__name__ == 'RelayError' else None)))
        raise SystemExit(1)
