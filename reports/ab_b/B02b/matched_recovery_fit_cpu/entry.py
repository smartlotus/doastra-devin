"""Freeze and operate the matched-exposure arm pair through the accepted CPU relay."""
import argparse
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
_oracle_spec = importlib.util.spec_from_file_location('accepted_oracle_operator', HERE.parent/'privileged_state_fit_cpu/entry.py')
oracle = importlib.util.module_from_spec(_oracle_spec)
_oracle_spec.loader.exec_module(oracle)

ROOT, base, launcher = oracle.ROOT, oracle.base, oracle.launcher
WORK = ROOT/'.runtime/ab_b_local_20261110/matched_recovery_fit_cpu_001'
REF = 'lotus30/doastra-ab-b-matched-recovery-fit-cpu-20261116-001'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sources():
    original = oracle.sources()
    return {name: original[name] for name in ('head.py', 'rgb_worker.py')} | {
        'matched_worker.py': (HERE/'worker.py').read_text(encoding='utf-8')}


def file_pins():
    return {name: sha256(code.encode()).hexdigest() for name, code in sources().items()}


def bindings():
    home = HERE.parent/'coverage_cache_cpu'
    validation_path = home/'CACHE_VALIDATION_001.json'
    value = base.read(validation_path)
    acceptance_path = home/'cloud001/shard_01/ARCHIVE_ACCEPTANCE.json'
    accepted = base.read(acceptance_path)
    frozen = base.read(home/'cloud001/CONTRACT_FROZEN.json')
    require(value['status'] == 'CACHE_BYTES_LABELS_SPLIT_AND_ENCODER_RECEIPTS_VERIFIED'
            and (value['contract_id'], value['compute'], value['archive']) ==
                (accepted['contract_id'], accepted['compute'], accepted['uploaded'])
            and accepted['contract_id'] == frozen['contract_id']
            and accepted['compute']['kernel_id'] == 145206144 and accepted['compute']['version'] == 1
            and accepted['provider_readback'] == 'FULL_BYTE_SHA256_PASS', 'accepted cache binding differs')
    archive_pin = lambda row: {key: row[key] for key in ('bytes', 'sha256')}
    cache = dict(archive=archive_pin(accepted['uploaded']), member=archive_pin(value['cache_npz']),
                 arrays=value['arrays'], roots=frozen['recovery_roots'], validation=base.proof(validation_path),
                 acceptance=base.proof(acceptance_path), compute=value['compute'])
    parent, old = oracle.controls()
    parent['archive'] = archive_pin(old['archive'])
    parent['endpoints'] = [dict(seed=row['seed'], checkpoint=row['training']['checkpoint'],
                                sampler_sha256=row['training']['sampler_batches_sha256'])
                           for row in old['endpoints'] if row['arm'] == 'BASE']
    for row in parent['endpoints']:
        checkpoint = row['checkpoint']
        require(checkpoint in old['archive']['members'], 'BASE checkpoint missing from original inventory')
    return cache, parent, frozen, old


def spec_for_dose():
    cache, parent, prior, old = bindings()
    return dict(schema='ab-b-matched-recovery-cpu-fit-frozen-v1', execution_enabled=True,
        authorization_source='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016 and B resumption 2026-11-16',
        cloud_ref=REF, plan=base.proof(HERE/'PLAN_001.md'),
        sources=[], kernel_sources=[item['compute']['ref']+'/1' for item in (cache, parent)],
        cache=cache, parent=parent, B01_acceptance=prior['B01_acceptance'], action_bounds_m=prior['action_bounds_m'],
        sources_sha256=file_pins(), seeds=[954111001, 954111002], arms=['HISTORICAL', 'RECOVERY'],
        optimizer=dict(name='AdamW', lr=3e-5, updates_per_endpoint=500, batch_size=16,
                       beta=.02, clip=10., weight_decay=0., initial_state='fresh'),
        development_reset_seeds=list(range(955116001, 955116009)),
        limits=dict(controls=0, physics_steps=0, fte_queries=0, teacher_queries=0, teacher_nfe=0,
                    resets=0, encoder_calls=0, optimizer_updates=2000, presentations=32000),
        enable_gpu=False, enable_tpu=False, enable_internet=False, automatic_replay=False,
        timing_projection=dict(prior_4000_update_seconds=old['elapsed_seconds'],
                               allowance_seconds=60, conservative_multiplier=4,
                               projected_seconds=old['elapsed_seconds']*2+60),
        shards=[dict(id=1, active_seconds=240, lease_seconds=600, archive_cap_bytes=24*1024**2)])


def admitted():
    require(not any(path.exists() for path in (ROOT/'STOP', WORK.parent/'STOP', WORK/'STOP')),
            'B-scoped STOP is active')


def freeze():
    admitted()
    require(not (WORK/'CONTRACT_FROZEN.json').exists(), 'preserve the existing fit contract')
    spec = spec_for_dose()
    qualification = base.read(HERE/'QUALIFICATION_001.json')
    require(qualification['status'] == 'REAL_CACHE_MATCHED_PAIR_SMOKE_PASS'
            and qualification['source_hashes'] == spec['sources_sha256']
            and qualification['cache'] == spec['cache']['archive']
            and qualification['parent'] == spec['parent']['archive']
            and qualification['optimizer_updates'] == 8
            and spec['timing_projection']['projected_seconds'] <= spec['shards'][0]['active_seconds'],
            'exact input and paired optimizer qualification required')
    spec.update(compiled_utc=datetime.now(timezone.utc).isoformat(),
                qualification=base.proof(HERE/'QUALIFICATION_001.json'))
    body = launcher.canonical(spec)
    require(len(body) < 48*1024, 'private relay spec capacity exceeded')
    spec['contract_id'] = sha256(body).hexdigest()
    WORK.mkdir(exist_ok=True)
    base.write(WORK/'CONTRACT_FROZEN.json', spec)
    return {key: spec[key] for key in ('contract_id', 'limits', 'shards')}


def load():
    spec = base.read(WORK/'CONTRACT_FROZEN.json')
    require(sha256(launcher.canonical({k: v for k, v in spec.items() if k != 'contract_id'})).hexdigest()
            == spec['contract_id'] and spec['sources_sha256'] == file_pins()
            and spec['plan'] == base.proof(HERE/'PLAN_001.md')
            and spec['qualification'] == base.proof(HERE/'QUALIFICATION_001.json'),
            'frozen source or inputs changed')
    return spec


def prepare(spec):
    admitted()
    latest = (datetime.now(timezone.utc)+timedelta(hours=3)).isoformat()
    runtime = dict(spec, latest_compute_start_utc=latest, active_shard=1)
    code = (f'SOURCES={sources()!r}\nimport os, sys\nfrom pathlib import Path\n'
            "os.environ['CUDA_VISIBLE_DEVICES']=''\n"
            "os.environ['OMP_NUM_THREADS']='2'\nos.environ['MKL_NUM_THREADS']='2'\n"
            "code_dir=Path('/kaggle/working/MATCHED_RECOVERY_CODE')\ncode_dir.mkdir()\n"
            "for name,text in SOURCES.items():\n    (code_dir/name).write_text(text, encoding='utf-8')\n"
            "sys.path.insert(0,str(code_dir))\nfrom matched_worker import cloud_job\n"
            f'cloud_job({runtime!r})\n')
    compile(code, 'matched-recovery-cpu-notebook', 'exec')
    target = WORK/'shard_01'
    target.mkdir()
    notebook = target/'notebook.ipynb'
    base.write(notebook, dict(nbformat=4, nbformat_minor=5, metadata=launcher.notebook_metadata(),
        cells=[dict(cell_type='code', id='matched-recovery-cpu-fit', execution_count=None, outputs=[],
                    metadata={}, source=code.splitlines(True))]))
    prepared = dict(contract_id=spec['contract_id'], shard=1, ref=REF, notebook=base.proof(notebook),
                    sources=spec['sources'], kernel_sources=spec['kernel_sources'],
                    latest_compute_start_utc=latest, automatic_replay=False)
    base.write(target/'SHARD_PREPARED.json', prepared)
    return prepared


def operation(name):
    launcher.HERE, launcher.RUNTIME = HERE, WORK
    launcher.configure()
    if name == 'freeze':
        return freeze()
    spec = load()
    if name == 'prepare':
        return prepare(spec)
    if name == 'bind-relay':
        admitted()
        return base.transport.bind_relay(ROOT, spec, WORK, 'e74fae5602e6261253e4d8cd6471a60b20ebe5e9')
    target = WORK/'shard_01'
    relay = base.transport.relay_module(ROOT)
    with relay.writer(WORK/'control_shard_01'):
        if name == 'submit':
            admitted()
            try:
                return launcher.submit(spec)
            except Exception as error:
                path = target/'SAVE_ERROR.json'
                if not path.exists():
                    base.write(path, dict(error_type=type(error).__name__,
                        http_status=getattr(getattr(error, 'response', None), 'status_code', None),
                        observed_utc=datetime.now(timezone.utc).isoformat(), automatic_replay=False))
                raise
        if name == 'publish':
            return base.transport.publish_shard(ROOT, spec, 1, target, True)
        if (target/'ARCHIVE_ACCEPTANCE.json').is_file():
            return base.read(target/'ARCHIVE_ACCEPTANCE.json')
        if (target/'drive_relay/TRANSFER_ATTEMPT.json').exists():
            return base.transport.observe_shard(ROOT, spec, 1, target)
        sys.path.insert(0, str(HERE.parent))
        import watch_formal
        return watch_formal.read_once(target)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('operation', choices=('freeze', 'prepare', 'bind-relay', 'submit', 'publish', 'observe'))
    try:
        print(json.dumps(operation(cli.parse_args().operation), indent=2))
    except Exception as error:
        safe = str(error) if isinstance(error, ValueError) or type(error).__name__ == 'RelayError' else None
        print(json.dumps(dict(error_type=type(error).__name__, safe_detail=safe)))
        raise SystemExit(1) from None
