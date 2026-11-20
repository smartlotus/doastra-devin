"""Prepare a separate CPU pixel/action audit after recovery archive acceptance."""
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
WORK = ROOT/'.runtime/ab_b_local_20261110/recovery_arrays_audit_cpu_001'
RECOVERY = ROOT/'.runtime/ab_b_local_20261110/recovery_portability_cpu_001'
REF = 'lotus30/doastra-ab-b-recovery-audit-cpu-20261115-001'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sources():
    return {name: (HERE/name).read_text(encoding='utf-8') for name in ('audit_arrays.py', 'audit_worker.py')} | {
        'serving.py': (HERE.parents[3]/'research/ab_b/serving.py').read_text(encoding='utf-8')}


def configure():
    launcher.HERE, launcher.RUNTIME = HERE, WORK
    launcher.configure()


def freeze():
    require(not WORK.exists() and not any(p.exists() for p in (ROOT/'STOP', WORK.parent/'STOP')), 'existing audit or STOP')
    module = importlib.util.spec_from_file_location('recovery_compact_accept', HERE/'accept.py')
    accept = importlib.util.module_from_spec(module)
    module.loader.exec_module(accept)
    source = base.read(RECOVERY/'CONTRACT_FROZEN.json')
    require(sha256(launcher.canonical({k: v for k, v in source.items() if k != 'contract_id'})).hexdigest()
            == source['contract_id'], 'original frozen recovery contract differs')
    folder = RECOVERY/'shard_01'
    compact_path = folder/'drive_relay/AB_B_B02A_RESULT.json'
    accepted = base.read(folder/'ARCHIVE_ACCEPTANCE.json')
    require(accepted['compact_result'] == base.proof(compact_path), 'accepted recovery compact changed')
    compact = base.read(compact_path)
    accept.audit(source, compact, accepted)
    text = sources()
    require(sha256(text['serving.py'].encode()).hexdigest() == source['sources_sha256']['ab_b/serving.py'],
            'original history codec differs')
    reviewed = base.read(HERE/'ARRAY_VERIFICATION_002.json')
    require(reviewed['status'] == 'INDEPENDENT_ARRAY_AUDIT_SYNTHETIC_PASS'
            and reviewed['source_hashes'] == {k: sha256(v.encode()).hexdigest() for k, v in text.items()},
            'independent exact-source audit verification required')
    for name, code in text.items():
        compile(code, name, 'exec')
    spec = dict(schema='ab-b-recovered-arrays-audit-cpu-frozen-v1', execution_enabled=True,
        authorization_source='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016; B continuation',
        cloud_ref=REF, compiled_utc=datetime.now(timezone.utc).isoformat(), sources=[],
        kernel_sources=[source['recovery_source']['kernel_source'], accepted['compute']['ref']+'/1'],
        B01_acceptance=source['B01_acceptance'], recovery_spec=source, recovery_compute=accepted['compute'],
        recovered_archive=compact['archive'], recovery_compact=dict(name='AB_B_B02A_RESULT.json', **base.proof(compact_path)),
        recovery_acceptance=base.proof(folder/'ARCHIVE_ACCEPTANCE.json'),
        verification=base.proof(HERE/'ARRAY_VERIFICATION_002.json'),
        sources_sha256={k: sha256(v.encode()).hexdigest() for k, v in text.items()},
        question='Do all354recovered pixel/joint/action windows match their original teacher query and executed H6 labels?',
        enable_gpu=False, enable_tpu=False, enable_internet=False, automatic_replay=False,
        limits=dict(controls=0, physics_steps=0, resets=0, restores=0, teacher_queries=0, teacher_nfe=0,
                    fte_queries=0, encoder_queries=0, optimizer_updates=0),
        shards=[dict(id=1, active_seconds=180, lease_seconds=360, archive_cap_bytes=4*1024**2)],
        stop_conditions=['First archive/member/NPY/header/pixel/joint/action/query/clock mismatch',
            '180active seconds plus60finalization; no replay or data filtering'],
        scope='Pure archived-array audit only. Development input identity does not establish expert quality, behavior or novelty.')
    body = launcher.canonical(spec)
    require(len(body) < 48*1024, 'independent audit contract exceeds relay limit')
    spec['contract_id'] = sha256(body).hexdigest()
    WORK.mkdir()
    base.write(WORK/'CONTRACT_FROZEN.json', spec)
    return dict(status='INDEPENDENT_ARRAY_AUDIT_FROZEN', contract_id=spec['contract_id'], bytes=len(body))


def load():
    spec = base.read(WORK/'CONTRACT_FROZEN.json')
    require(sha256(launcher.canonical({k: v for k, v in spec.items() if k != 'contract_id'})).hexdigest() == spec['contract_id']
            and spec['sources_sha256'] == {k: sha256(v.encode()).hexdigest() for k, v in sources().items()}
            and spec['verification'] == base.proof(HERE/'ARRAY_VERIFICATION_002.json'), 'frozen independent audit differs')
    return spec


def prepare(spec):
    target = WORK/'shard_01'
    require(not target.exists(), 'preserve existing independent audit preparation')
    latest = (datetime.now(timezone.utc)+timedelta(hours=3)).isoformat()
    text = sources()
    runtime = dict(spec, latest_compute_start_utc=latest, active_shard=1)
    code = (f'SOURCES={text!r}\nnamespace={{"__name__":"frozen_array_audit"}}\n'
            'exec(compile(SOURCES["audit_worker.py"],"frozen-array-audit","exec"),namespace)\n'
            f'namespace["run"]({runtime!r},SOURCES)\n')
    compile(code, 'array-audit-notebook', 'exec')
    target.mkdir()
    base.write(target/'notebook.ipynb', dict(nbformat=4, nbformat_minor=5, metadata=launcher.notebook_metadata(),
        cells=[dict(cell_type='code', id='recovered-array-audit', execution_count=None, metadata={}, outputs=[], source=code.splitlines(True))]))
    prepared = dict(contract_id=spec['contract_id'], shard=1, ref=REF, notebook=base.proof(target/'notebook.ipynb'),
        sources=[], kernel_sources=spec['kernel_sources'], latest_compute_start_utc=latest, automatic_replay=False)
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
        print(json.dumps(dict(error_type=type(error).__name__, safe_detail=str(error) if isinstance(error, ValueError) else None)))
        raise SystemExit(1)
