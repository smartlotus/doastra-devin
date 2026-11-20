"""Zero-native cloud-only audit of recovered image/action arrays."""
from datetime import datetime, timezone
from hashlib import file_digest, sha256
import json
from pathlib import Path
import signal
import tarfile
import time


def require(condition, message):
    if not condition:
        raise ValueError(message)


def proof(path):
    with path.open('rb') as stream:
        return dict(bytes=path.stat().st_size, sha256=file_digest(stream, 'sha256').hexdigest())


def write(path, value):
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def run(spec, sources):
    import sys
    import numpy as np
    working = Path('/kaggle/working')
    require(Path.cwd() == working and not Path('/dev/nvidia0').exists(), 'CPU cloud working directory required')
    started = time.monotonic()
    def expired(*_):
        raise TimeoutError('independent array audit active cap')
    signal.signal(signal.SIGALRM, expired)
    signal.alarm(spec['shards'][0]['active_seconds'])
    out = working/'INDEPENDENT_ARRAY_AUDIT'
    out.mkdir(exist_ok=False)
    failure, result, phase = None, None, 'admission'
    try:
        require(datetime.now(timezone.utc) < datetime.fromisoformat(spec['latest_compute_start_utc']), 'audit start window expired')
        body = {k: v for k, v in spec.items() if k not in ('contract_id', 'latest_compute_start_utc', 'active_shard')}
        require(sha256(json.dumps(body, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
                == spec['contract_id'], 'audit contract digest differs')
        require({k: sha256(v.encode()).hexdigest() for k, v in sources.items()} == spec['sources_sha256'], 'audit code differs')
        code = working/'INDEPENDENT_AUDIT_CODE'
        code.mkdir(exist_ok=False)
        for name, source in sources.items():
            (code/name).write_text(source, encoding='utf-8', newline='\n')
        sys.path.insert(0, str(code))
        from audit_arrays import audit
        from serving import prepare_history
        def find(pin):
            matches = [p for p in Path('/kaggle/input').rglob(pin['name']) if p.is_file()
                       and p.stat().st_size == pin['bytes'] and proof(p)['sha256'] == pin['sha256']]
            require(len(matches) == 1, 'exact audited source absent or ambiguous')
            return matches[0]
        original = find(spec['recovery_spec']['recovery_source']['archive'])
        recovered = find(spec['recovered_archive'])
        compact = find(spec['recovery_compact'])
        phase = 'independent_pixels_joints_actions'
        result = audit(original.read_bytes(), recovered.read_bytes(), json.loads(compact.read_bytes()),
                       spec['recovery_spec'], prepare_history)
        require(result['status'] == 'ARRAYS_MATCH_ORIGINAL_INPUT_AND_ACTION_PROOFS'
                and result['full_windows'] == result['history_proofs_checked'] == 354,
                'independent audit did not return the complete original-proof result')
        require(time.monotonic()-started < spec['shards'][0]['active_seconds'], 'audit cap exceeded before commit')
        write(out/'ARRAY_AUDIT.json', result)
    except Exception as error:
        failure = dict(type=type(error).__name__, phase=phase)
        if isinstance(error, (ValueError, TimeoutError)):
            failure['message'] = str(error)[:400]
    finally:
        signal.alarm(60)
    counts = dict(spec['limits'])
    require(not any(counts.values()), 'audit cannot request native/model/training work')
    answer = dict(contract_id=spec['contract_id'], shard=1, status='COMPLETE' if failure is None else 'INCOMPLETE',
        diagnostic_type='independent_recovered_pixel_action_audit', result=result, failure=failure, pending=None,
        counts=counts, episodes=[], samples=[], numpy_version=np.__version__, active_seconds=time.monotonic()-started,
        automatic_replay=False, source_compute=spec['recovery_compute'], training_data_admitted=False,
        scope='Array identity qualification only; development cuts, no new policy or method result.')
    write(out/'TERMINAL.json', answer)
    files = sorted(out.iterdir())
    members = [dict(path=p.name, **proof(p)) for p in files]
    archive = working/'AB_B_B02A_NATIVE.tar'
    with tarfile.open(archive, 'x', format=tarfile.USTAR_FORMAT) as tar:
        for p in files:
            tar.add(p, arcname=p.name, recursive=False)
    require(archive.stat().st_size <= spec['shards'][0]['archive_cap_bytes'], 'audit archive cap exceeded')
    answer['archive'] = dict(name=archive.name, **proof(archive), members=members)
    require(len(json.dumps(answer).encode()) <= 256*1024, 'audit compact cap exceeded')
    write(working/'AB_B_B02A_RESULT.json', answer)
    signal.alarm(0)
    print(json.dumps(dict(status=answer['status'], failure=failure, active_seconds=answer['active_seconds'])), flush=True)
