"""Freeze one CPU fit job and reuse the accepted private Save/archive operator."""
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'motion_readout_cpu'))
import cpu_entry as launcher

ROOT, TASK, base = launcher.ROOT, launcher.TASK, launcher.base
WORK = ROOT / '.runtime/ab_b_local_20261110/rgb_context_fit_cpu_001'
REF = 'lotus30/doastra-b-rgb-context-fit-20261115-001'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sources():
    return {name: (HERE / name).read_text(encoding='utf-8') for name in ('head.py', 'worker.py')}


def configure():
    launcher.HERE, launcher.RUNTIME = HERE, WORK
    launcher.configure()


def freeze():
    require(not (WORK / 'CONTRACT_FROZEN.json').exists(), 'original fit contract must be retained')
    require(not any(p.exists() for p in (ROOT / 'STOP', WORK.parent / 'STOP', WORK / 'STOP')), 'STOP present')
    qualified = base.read(WORK / 'QUALIFICATION_001.json')
    require(qualified['status'] == 'REAL_CACHE_INITIAL_PARITY_PASS'
            and qualified['normalized_outputs_bitwise_equal'] and qualified['original_normalization_bitwise_equal']
            and qualified['head'] == base.proof(HERE / 'head.py'), 'real cache head qualification differs')
    index = base.read(WORK / 'INPUT_INDEX_001.json')
    require(index['status'] == 'PRIVATE_VERSION1_INDEX_VERIFIED' and index['private'] is True,
            'private exact input index unavailable')
    packet = base.read(WORK / 'PACKET_001.json')
    require(index['files']['RGB_CONTEXT_INPUT.npz'] == packet['packet']
            and base.proof(WORK / 'input/RGB_CONTEXT_INPUT.npz') == packet['packet'], 'input packet changed')
    prior = base.read(ROOT / '.runtime/ab_b_local_20261110/learning_rate_probe_001/CONTRACT_FROZEN.json')
    text = sources()
    for name, code in text.items():
        compile(code, name, 'exec')
    projection = qualified['projected_4000_update_seconds'] * 3 + 60
    require(projection <= 360, 'observed training projection exceeds new CPU cap')
    spec = dict(schema='ab-b-rgb-context-cpu-fit-frozen-v1', execution_enabled=True,
                authorization_source='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016 and B resumption2026-11-14',
                question='Does explicit decision-time RGB context improve matched historical action fitting?',
                scope='Conventional baseline only; historical945train/223diagnostic windows; no native method admission.',
                cloud_ref=REF, compiled_utc=datetime.now(timezone.utc).isoformat(),
                sources=[index['dataset_ref']], kernel_sources=[], B01_acceptance=prior['B01_acceptance'],
                input_packet=packet['packet'], input_arrays=packet['arrays'],
                input_preparation=base.proof(HERE.parent / 'rgb_context_preparation_cpu/INPUT_RECEIPT_001.json'),
                plan=base.proof(HERE / 'PLAN_001.md'), qualification=base.proof(WORK / 'QUALIFICATION_001.json'),
                sources_sha256={name: sha256(code.encode()).hexdigest() for name, code in text.items()},
                seeds=[954111001, 954111002], arms=['BASE', 'RGB_CONTEXT'],
                limits=dict(controls=0, physics_steps=0, teacher_queries=0, teacher_nfe=0,
                            fte_queries=0, resets=0, optimizer_updates=4000, presentations=64000),
                optimizer=dict(name='AdamW', lr=3e-4, weight_decay=0., beta=.02, grad_clip=10.,
                               batch_size=16, updates_per_endpoint=1000, cpu_threads=2),
                decision_rule=dict(endpoint=1000, each_seed_validation_ratio_max=.95, each_seed_train_ratio_max=1.05,
                                   both_arms_train_and_validation_improve_from_initial=True,
                                   positive='RGB_CONTEXT_FIT_SIGNAL_ONLY', otherwise='CLOSE_THIS_RGB_CONTEXT_FIT_RECIPE'),
                enable_gpu=False, enable_tpu=False, enable_internet=False,
                shards=[dict(id=1, active_seconds=360, lease_seconds=600, archive_cap_bytes=24*1024**2)],
                timing_projection=dict(engineering_optimizer_seconds=qualified['optimizer_seconds'],
                                       measured_updates=6, multiplier=3, finalization_allowance_seconds=60,
                                       projected_seconds=projection),
                engineering_cost=dict(real_cache_disposable_optimizer_updates=6, presentations=96,
                                      synthetic_resume_optimizer_updates=12),
                old_unknown_observation_save=dict(contract_id='0032b2e45d9d4d4b3b7f6e9e24cdba41d84d1ee25c1ee2668b38924521623408',
                    disposition='NO_REPLAY_PLANNED; original identity/spend remain UNKNOWN', active_seconds_ceiling=600),
                stop_conditions=['Input or initial parity mismatch', '360active-second cap or scoped STOP before next attempt',
                                 'Incomplete or negative results retained; no automatic replay or seed/dose search'],
                automatic_replay=False)
    spec['contract_id'] = sha256(launcher.canonical(spec)).hexdigest()
    base.write(WORK / 'CONTRACT_FROZEN.json', spec)
    return dict(status='RGB_CONTEXT_CPU_FIT_FROZEN', contract_id=spec['contract_id'], projected_seconds=projection)


def load():
    spec = base.read(WORK / 'CONTRACT_FROZEN.json')
    require(sha256(launcher.canonical({k: v for k, v in spec.items() if k != 'contract_id'})).hexdigest()
            == spec['contract_id'], 'frozen fit digest differs')
    require(spec['sources_sha256'] == {name: sha256(code.encode()).hexdigest() for name, code in sources().items()}
            and spec['plan'] == base.proof(HERE / 'PLAN_001.md'), 'frozen fit source or plan changed')
    return spec


def prepare(spec):
    target = WORK / 'shard_01'
    require(not target.exists(), 'existing notebook preparation must be retained')
    text = sources()
    latest = (datetime.now(timezone.utc)+timedelta(hours=3)).isoformat()
    runtime = dict(spec, latest_compute_start_utc=latest, active_shard=1)
    code = (f'SOURCES = {text!r}\n'
            'import os, sys\nfrom pathlib import Path\n'
            "os.environ['CUDA_VISIBLE_DEVICES'] = ''\n"
            "os.environ['OMP_NUM_THREADS'] = '2'\nos.environ['MKL_NUM_THREADS'] = '2'\n"
            "module_root = Path('/kaggle/working/RGB_CONTEXT_CODE')\nmodule_root.mkdir(exist_ok=False)\n"
            "for name, source in SOURCES.items():\n    with (module_root / name).open('x', encoding='utf-8', newline='\\n') as out:\n        out.write(source)\n"
            'sys.path.insert(0, str(module_root))\nfrom worker import cloud_job\n'
            f'cloud_job({runtime!r})\n')
    compile(code, 'rgb-context-fit-notebook', 'exec')
    target.mkdir()
    base.write(target / 'notebook.ipynb', dict(nbformat=4, nbformat_minor=5, metadata=launcher.notebook_metadata(),
        cells=[dict(cell_type='code', id='rgb-context-cpu-fit', execution_count=None, outputs=[],
                    metadata={}, source=code.splitlines(True))]))
    prepared = dict(contract_id=spec['contract_id'], shard=1, ref=spec['cloud_ref'],
                    notebook=base.proof(target / 'notebook.ipynb'), sources=spec['sources'], kernel_sources=[],
                    latest_compute_start_utc=latest, automatic_replay=False)
    base.write(target / 'SHARD_PREPARED.json', prepared)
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
    with relay.writer(WORK / 'control_shard_01'):
        if name == 'submit':
            try:
                return launcher.submit(spec)
            except Exception as error:
                path = WORK / 'shard_01/SAVE_ERROR.json'
                if not path.exists():
                    base.write(path, dict(error_type=type(error).__name__,
                        http_status=getattr(getattr(error, 'response', None), 'status_code', None),
                        observed_utc=datetime.now(timezone.utc).isoformat(), automatic_replay=False))
                raise
        if name == 'publish':
            return base.transport.publish_shard(ROOT, spec, 1, WORK / 'shard_01', True)
        if not (WORK / 'shard_01/drive_relay/TRANSFER_ATTEMPT.json').exists():
            sys.path.insert(0, str(HERE.parent))
            import watch_formal
            return watch_formal.read_once(WORK / 'shard_01')
        return base.transport.observe_shard(ROOT, spec, 1, WORK / 'shard_01')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=('freeze', 'prepare', 'bind-relay', 'submit', 'publish', 'observe'))
    try:
        print(json.dumps(operation(parser.parse_args().operation), indent=2))
    except Exception as error:
        print(json.dumps(dict(error_type=type(error).__name__, safe_detail=str(error) if isinstance(error, ValueError) else None)))
        raise SystemExit(1)
