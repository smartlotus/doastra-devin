"""Operate a common CPU condition cache from accepted historical and recovery inputs."""
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'recovery_observations_cpu'))
import portability_entry as recovery

ROOT, base, launcher = recovery.ROOT, recovery.base, recovery.launcher
WORK = recovery.WORK.parent/'coverage_cache_cpu_001'
REF = 'lotus30/doastra-ab-b-coverage-cache-cpu-20261115-001'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def bundle():
    old, source = recovery.prior.load()
    original = recovery.prior.original()[0]
    old = dict(old, **{name: original[name] for name in ('teacher_files', 'head_files', 'encoder_tensor_sha256')})
    environment = dict(old['environment'])
    source = {name: code for name, code in source.items() if name in
              ('a02_cloud_runtime.py', 'a02_cloud_native.py', 'ab_b/__init__.py', 'ab_b/serving.py')}
    parent = (HERE.parent/'recovery_observations_cpu/cloud_runtime_002.py').read_text(encoding='utf-8')
    before = "ledger = json.loads((output/'LEDGER.json').read_bytes()) if (output/'LEDGER.json').is_file() else None"
    after = "ledger = json.loads((output/'ENCODER_LEDGER.json').read_bytes()) if (output/'ENCODER_LEDGER.json').is_file() else None"
    require(parent.count(before) == 1, 'cache parent ledger binding changed')
    parent = parent.replace(before, after)
    before = "returned_counts=(result or ledger or {}).get('returned_counts', {}),"
    after = "returned_counts=dict(spec['limits'], encoder_calls=(ledger or {}).get('returned', 0)),"
    require(parent.count(before) == 1, 'cache parent returned-call binding changed')
    parent = parent.replace(before, after)
    before = "attempted_counts=(result or ledger or {}).get('attempted_counts', {}),"
    after = "attempted_counts=dict(spec['limits'], encoder_calls=(ledger or {}).get('attempted', 0)),"
    require(parent.count(before) == 1, 'cache parent attempted-call binding changed')
    parent = parent.replace(before, after)
    before = "counts = (result or {}).get('counts', (ledger or {}).get('counts', {}))"
    after = "counts = dict(spec['limits'], encoder_calls=(ledger or {}).get('validated', 0))"
    require(parent.count(before) == 1, 'cache parent count binding changed')
    parent = parent.replace(before, after)
    before = "diagnostic_type='historical_teacher_observation_recovery'"
    require(parent.count(before) == 1, 'cache envelope changed')
    parent = parent.replace(before, "diagnostic_type='same_cpu_historical_recovery_condition_cache'")
    before = "controls_are_historical_recovery=True"
    parent = parent.replace(before, "controls_are_historical_recovery=False")
    before = "counts_semantics='verified native work; complete recovered roots require atomic root receipts'"
    parent = parent.replace(before, "counts_semantics='validated encoder calls and zero new physics or policy work'")
    source.update({'cache_runtime_base.py': parent,
                   'cloud_runtime.py': (HERE/'runtime.py').read_text(encoding='utf-8'),
                   'ab_b/coverage_extract.py': (HERE/'extract.py').read_text(encoding='utf-8'),
                   'ab_b/native_policy.py': (HERE.parents[3]/'research/ab_b/native_policy.py').read_text(encoding='utf-8')})
    return old, source, environment


def freeze():
    require(not WORK.exists() and not any(path.exists() for path in (ROOT/'STOP', WORK.parent/'STOP')),
            'existing cache identity or STOP requires reconciliation')
    old, source, environment = bundle()
    acceptance = base.read(HERE.parent/'recovery_observations_cpu/INDEPENDENT_ARRAY_AUDIT_ACCEPTED_001.json')
    rstage = recovery.WORK/'shard_01'
    saved = base.read(rstage/'ARCHIVE_ACCEPTANCE.json')
    compact = base.read(rstage/'drive_relay/AB_B_B02A_RESULT.json')
    require(acceptance['status'] == 'RECOVERED_DEVELOPMENT_ARRAY_IDENTITIES_ACCEPTED'
            and acceptance['analysis']['full_windows'] == 354 and saved['compute']['kernel_id'] == 145200756
            and saved['provider_readback'] == 'FULL_BYTE_SHA256_PASS'
            and acceptance['recovery_archive'] == saved['uploaded'], 'recovered array audit required')
    directory = WORK.parent/'bottleneck_inputs_001/staging'
    manifest = base.read(directory/'AB_B_BOTTLENECK_INPUT.json')
    stats = base.read(directory/'ACTION_STATS.json')
    require(base.proof(directory/'AB_B_BOTTLENECK_INPUT.json')['sha256']
            == 'b2e631960b147c2dc3783fd663d51c3fa1beabca69f314f5fce0af024ab04dc9'
            and base.proof(directory/'ACTION_STATS.json') == manifest['action_stats'], 'historical source identity differs')
    proof = base.read(HERE/'VERIFICATION_001.json')
    pins = {name: sha256(code.encode()).hexdigest() for name, code in source.items()}
    require(proof['status'] == 'COVERAGE_CACHE_IMPLEMENTATION_PASS' and proof['source_hashes'] == pins,
            'actual cache source verification required')
    for name, code in source.items():
        compile(code, name, 'exec')
    limits = dict(controls=0, physics_steps=0, resets=0, restores=0, teacher_queries=0,
                  teacher_nfe=0, fte_queries=0, optimizer_updates=0, encoder_calls=1524)
    spec = dict(schema='ab-b-same-cpu-coverage-cache-frozen-v1', execution_enabled=True,
        cloud_ref=REF, authorization_source='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016',
        compiled_utc=datetime.now(timezone.utc).isoformat(),
        question='Can the same frozen CPU encoder produce a validated common cache for1522 historical and recovery histories?',
        environment=environment, sources=[*old['sources'], 'lotus30/doastra-ab-b-bottleneck-input-20261111-001/1'],
        kernel_sources=[saved['compute']['ref']+'/1'], B01_acceptance=old['B01_acceptance'],
        recovery_source=dict(archive=compact['archive'], compute=saved['compute']),
        recovery_roots=old['roots'], recovery_audit=acceptance['analysis']['roots'],
        array_audit_acceptance=base.proof(HERE.parent/'recovery_observations_cpu/INDEPENDENT_ARRAY_AUDIT_ACCEPTED_001.json'),
        historical_manifest=manifest, historical_manifest_pin=base.proof(directory/'AB_B_BOTTLENECK_INPUT.json'),
        action_stats=stats, action_bounds_m=old['action_bounds_m'], teacher_files=old['teacher_files'],
        head_files=old['head_files'], encoder_tensor_sha256=old['encoder_tensor_sha256'],
        limits=limits, encoder_calls=1524, unique_histories=1522,
        sources_sha256=pins, verification=base.proof(HERE/'VERIFICATION_001.json'), plan=base.proof(HERE/'PLAN_001.md'),
        enable_gpu=False, enable_tpu=False, enable_internet=False, automatic_replay=False,
        shards=[dict(id=1, active_seconds=1800, lease_seconds=2400, archive_cap_bytes=16*1024**2)],
        stop_conditions=['Source, history, label or deterministic same-process encoder mismatch',
            'Eight-history throughput estimate cannot fit the remaining active budget',
            'Scoped STOP,1800active seconds,1524attempted calls or16MiB cloud archive limit'])
    body = launcher.canonical(spec)
    # The full original input roster is intentionally bound by bytes in this contract.
    require(len(body) < 128*1024, 'condition cache contract is unexpectedly large')
    spec['contract_id'] = sha256(body).hexdigest()
    WORK.mkdir()
    base.write(WORK/'CONTRACT_FROZEN.json', spec)
    return dict(status='CPU_COVERAGE_CACHE_FROZEN', contract_id=spec['contract_id'], bytes=len(body))


def load():
    spec = base.read(WORK/'CONTRACT_FROZEN.json')
    _, source, _ = bundle()
    require(sha256(launcher.canonical({k: v for k, v in spec.items() if k != 'contract_id'})).hexdigest()
            == spec['contract_id'] and spec['cloud_ref'] == REF
            and spec['sources_sha256'] == {k: sha256(v.encode()).hexdigest() for k, v in source.items()}
            and spec['verification'] == base.proof(HERE/'VERIFICATION_001.json')
            and spec['plan'] == base.proof(HERE/'PLAN_001.md'), 'frozen cache source or inputs changed')
    return spec, source


def prepare(spec, source):
    target = WORK/'shard_01'
    require(not target.exists(), 'preserve existing cache notebook preparation')
    latest = (datetime.now(timezone.utc)+timedelta(hours=3)).isoformat()
    runtime = dict(spec, latest_compute_start_utc=latest, active_shard=1)
    code = (f'SOURCES={source!r}\nnamespace={{"__name__":"frozen_cache_runtime"}}\n'
            'exec(compile(SOURCES["cache_runtime_base.py"],"frozen-cache-parent","exec"),namespace)\n'
            f'namespace["notebook_main"]({runtime!r},SOURCES)\n')
    compile(code, 'common-cpu-cache', 'exec')
    target.mkdir()
    notebook = target/'notebook.ipynb'
    base.write(notebook, dict(nbformat=4, nbformat_minor=5, metadata=launcher.notebook_metadata(),
        cells=[dict(cell_type='code', id='same-cpu-cache', execution_count=None, outputs=[], metadata={}, source=code.splitlines(True))]))
    value = dict(contract_id=spec['contract_id'], shard=1, ref=REF, notebook=base.proof(notebook),
        sources=spec['sources'], kernel_sources=spec['kernel_sources'], latest_compute_start_utc=latest, automatic_replay=False)
    base.write(target/'SHARD_PREPARED.json', value)
    return value


def operation(name):
    launcher.HERE, launcher.RUNTIME = HERE, WORK
    launcher.configure()
    if name == 'freeze':
        return freeze()
    spec, source = load()
    if name == 'prepare':
        return prepare(spec, source)
    if name == 'bind-relay':
        return base.transport.bind_relay(ROOT, spec, WORK, 'e74fae5602e6261253e4d8cd6471a60b20ebe5e9')
    target = WORK/'shard_01'
    relay = base.transport.relay_module(ROOT)
    with relay.writer(WORK/'control_shard_01'):
        if name == 'submit':
            return launcher.submit(spec)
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
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=('freeze', 'prepare', 'bind-relay', 'submit', 'publish', 'observe'))
    try:
        print(json.dumps(operation(parser.parse_args().operation), indent=2))
    except Exception as error:
        print(json.dumps(dict(error_type=type(error).__name__, safe_detail=str(error) if isinstance(error, ValueError) else None)))
        raise SystemExit(1)
