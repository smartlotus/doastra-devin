"""Freeze, submit, and observe one CPU portability experiment."""
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys

import retry_entry_002 as prior

HERE = Path(__file__).resolve().parent
ROOT, base, launcher = prior.ROOT, prior.base, prior.launcher
WORK = prior.WORK.parent/'recovery_portability_cpu_001'
REF = 'lotus30/doastra-ab-b-portability-cpu-20261115-001'
PLAN = HERE/'PORTABILITY_PLAN_001.md'
VERIFY = HERE/'PORTABILITY_VERIFICATION_001.json'
READOUT = {'dxy_abs_m': 1e-12, 'yaw_abs_deg': 1e-10, 'max_comparisons': 2144}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def runtime_source(text):
    old = "    counts = (result or {}).get('counts', (ledger or {}).get('counts', {}))"
    added = """    witness_path = output/'PORTABILITY_READOUT.json'
    witness = json.loads(witness_path.read_bytes()) if witness_path.is_file() else None
    if result and result.get('status') == 'COMPLETE' and (
            not witness or witness.get('contract_id') != spec['contract_id']
            or witness.get('comparisons') != spec['portability']['max_comparisons']
            or witness.get('status') != 'COMPLETE'):
        failure = dict(type='MissingPortabilityEvidence', phase='closeout')
"""
    require(text.count(old) == 1, 'pinned runtime closeout changed')
    text = text.replace(old, added+old)
    old = "                  source_compute=spec['recovery_source']['compute'], worker=result, ledger=ledger, counts=counts,"
    added = "                  portability_readout=witness,\n"
    require(text.count(old) == 1, 'pinned compact envelope changed')
    return text.replace(old, added+old)


def source_bundle():
    spec, sources = prior.load()
    bundle = dict(sources)
    bundle['cloud_runtime.py'] = runtime_source(sources['cloud_runtime.py'])
    bundle['ab_b/recovery_replay_base.py'] = sources['ab_b/recovery_replay.py']
    bundle['ab_b/recovery_replay.py'] = (HERE/'replay_portability.py').read_text(encoding='utf-8')
    return spec, bundle


def source_hashes(bundle):
    return {name: sha256(code.encode()).hexdigest() for name, code in bundle.items()}


def freeze():
    require(not WORK.exists() and not any(path.exists() for path in (ROOT/'STOP', WORK.parent/'STOP')),
            'existing portability identity or STOP requires reconciliation')
    old, bundle = source_bundle()
    closeout = base.read(HERE/'RECOVERY_CLOSEOUT_002.json')
    receipts = closeout['attempts']
    require([row['compute']['kernel_id'] for row in receipts] == [145166819, 145172074]
            and all(row['compute']['version'] == 1
                    and row['archive']['provider_readback'] == 'FULL_BYTE_SHA256_PASS' for row in receipts)
            and receipts[1]['compute']['ref'] == old['cloud_ref'] and closeout['complete_roots'] == 0
            and closeout['physical_controls_attempted'] == 9 and closeout['active_seconds_total'] < 900,
            'closed prior recovery ledger differs')
    local = base.read(HERE/'STEP243_LOCAL_RESULT.json')
    require(local['status'] == 'NINE_CONTROL_HASH_PROBE_PASS'
            and [row['step'] for row in local['rows']] == list(range(235, 244))
            and all(all(row['fields_equal'].values()) for row in local['rows']),
            'exact local prefix witness required')
    verification = base.read(VERIFY)
    require(verification['status'] == 'PORTABILITY_SYNTHETIC_CHECKS_PASS'
            and verification['source_hashes'] == source_hashes(bundle), 'tested portability source differs')
    for name, code in bundle.items():
        compile(code, name, 'exec')
    spec = {name: value for name, value in old.items() if name not in ('contract_id', 'technical_repair')}
    spec.update(schema='ab-b-teacher-observation-cpu-portability-frozen-v1',
        question='Do all four historical teacher branches reproduce exact state/input identities on Kaggle CPU?',
        authority_basis='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016; independently scoped portability experiment',
        compiled_utc=datetime.now(timezone.utc).isoformat(), cloud_ref=REF,
        plan=base.proof(PLAN), verification=base.proof(VERIFY), portability=READOUT,
        prior_closed_recovery=dict(contract_id=old['contract_id'], closeout=base.proof(HERE/'RECOVERY_CLOSEOUT_002.json'),
            active_seconds=closeout['active_seconds_total'], native_controls=9, physics_substeps=450,
            resets=1, restores=1, committed_roots=0, budget_closed=True),
        independent_local_diagnostic=dict(receipt=base.proof(HERE/'STEP243_LOCAL_RESULT.json'),
            active_seconds=local['seconds'], **local['counters_attempted']),
        sources_sha256=source_hashes(bundle),
        shards=[dict(id=1, active_seconds=900, lease_seconds=1200,
                     archive_cap_bytes=old['output_cap_bytes'], limits=old['limits'])],
        timing_projection=dict(setup_and_first_nine_seconds=receipts[1]['active_seconds'],
            measured_render_seconds=53.304, measured_frames=484, projected_frames=2144, safety_multiplier=2,
            projected_active_seconds=receipts[1]['active_seconds']+53.304/484*2144*2,
            finalization_seconds_cap=60, physics_and_provider_uncertain=True),
        decision_rule=dict(complete='EXACT_PRIMARY_PORTABILITY_AND_BOUNDED_READOUT',
            primary_mismatch='STOP_AND_REPORT_ALL_EXACT_FIELDS_AT_FIRST_DIVERGENCE',
            scalar_mismatch='STOP_AND_REPORT_ABSOLUTE_RESIDUAL', training_data_admitted=False),
        stop_conditions=['Primary identity mismatch, scalar outside the prospectively fixed bound, or source mismatch',
            'Scoped STOP or 900 active seconds, with 60 seconds finalization within the lease',
            'Original counters, comparison bytes or archive bytes reach their caps; no automatic replay'])
    body = launcher.canonical(spec)
    require(len(body) < 48*1024 and spec['timing_projection']['projected_active_seconds'] < 900,
            'portability contract or projected work exceeds cap')
    spec['contract_id'] = sha256(body).hexdigest()
    WORK.mkdir()
    base.write(WORK/'CONTRACT_FROZEN.json', spec)
    return dict(status='PORTABILITY_FROZEN_NOT_SUBMITTED', contract_id=spec['contract_id'], bytes=len(body))


def load():
    spec = base.read(WORK/'CONTRACT_FROZEN.json')
    old, bundle = source_bundle()
    require(sha256(launcher.canonical({key: value for key, value in spec.items() if key != 'contract_id'})).hexdigest()
                == spec['contract_id'] and spec['cloud_ref'] == REF,
            'frozen portability contract differs')
    require(spec['sources_sha256'] == source_hashes(bundle) and spec['plan'] == base.proof(PLAN)
            and spec['verification'] == base.proof(VERIFY) and spec['portability'] == READOUT
            and spec['prior_closed_recovery']['contract_id'] == old['contract_id'],
            'frozen portability source or prior identity differs')
    return spec, bundle


def prepare(spec, bundle):
    target = WORK/'shard_01'
    require(not target.exists(), 'preserve existing portability preparation')
    latest = (datetime.now(timezone.utc)+timedelta(hours=3)).isoformat()
    runtime = dict(spec, latest_compute_start_utc=latest, active_shard=1)
    code = (f'SOURCES = {bundle!r}\nimport os\n'
            "os.environ['CUDA_VISIBLE_DEVICES']=''\nos.environ['OMP_NUM_THREADS']='2'\nos.environ['MKL_NUM_THREADS']='2'\n"
            "namespace={'__name__':'frozen_portability_runtime'}\n"
            "exec(compile(SOURCES['cloud_runtime.py'],'frozen-portability-runtime','exec'),namespace)\n"
            f"namespace['notebook_main']({runtime!r},SOURCES)\n")
    compile(code, 'recovery-portability-cpu', 'exec')
    target.mkdir()
    notebook = target/'notebook.ipynb'
    base.write(notebook, dict(nbformat=4, nbformat_minor=5, metadata=launcher.notebook_metadata(),
        cells=[dict(cell_type='code', id='recovery-portability-cpu', execution_count=None, outputs=[],
                    metadata={}, source=code.splitlines(True))]))
    binding = dict(contract_id=spec['contract_id'], shard=1, ref=REF, notebook=base.proof(notebook),
        sources=spec['sources'], kernel_sources=spec['kernel_sources'], latest_compute_start_utc=latest, automatic_replay=False)
    base.write(target/'SHARD_PREPARED.json', binding)
    return binding


def operation(name):
    launcher.HERE, launcher.RUNTIME = HERE, WORK
    launcher.configure()
    if name == 'freeze':
        return freeze()
    spec, bundle = load()
    if name == 'prepare':
        return prepare(spec, bundle)
    if name == 'bind-relay':
        return base.transport.bind_relay(ROOT, spec, WORK, 'e74fae5602e6261253e4d8cd6471a60b20ebe5e9')
    target = WORK/'shard_01'
    relay = base.transport.relay_module(ROOT)
    with relay.writer(WORK/'control_shard_01'):
        if name == 'submit':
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
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=('freeze', 'prepare', 'bind-relay', 'submit', 'publish', 'observe'))
    try:
        print(json.dumps(operation(parser.parse_args().operation), indent=2))
    except Exception as error:
        print(json.dumps(dict(error_type=type(error).__name__, safe_detail=str(error) if isinstance(error, ValueError) else None)))
        raise SystemExit(1)
