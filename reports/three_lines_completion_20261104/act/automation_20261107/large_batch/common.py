"""Fixed ACT contract, package locations and byte proofs."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sys

from runtime.session_policy import policy_for_revision

HERE = Path(__file__).resolve().parent
ACT = HERE.parent
ROOT = HERE.parents[3]
RECOVERY = ROOT / 'reports/three_lines_completion_20261031/act/recovery026_native'
LEGACY = RECOVERY / 'input_visibility_diagnosis'
BASE029 = LEGACY / 'transport029/prepared001'
BASE033 = ACT / 'continuation006/prepared001'
OLD025 = RECOVERY.parent / 'recovery025/frontier_candidate002'
OUTPUTS = Path('E:/doastraforgpt_three_lines_20261101/outputs')
SCRATCH = OUTPUTS.parent / 'act_finite_chain_scratch'
SDK = ROOT / '.runtime/kaggle_adapter_20261024/venv/Scripts/python.exe'
DNS = ROOT / 'reports/three_lines_completion_20261101/proxy_repair/dns_https_runner.py'
CONTRACT = 'eb8a581f884ffc46fd17104bb66052d80c517e24bbf8c0a4d0c7a9513eb91af0'
UNKNOWN = ['2036103200/home/24_7101', '2036103204/home/24_7101']
INHERITED = 31
LEGACY_COUNT = 17
SESSION_SECONDS = 2400
QUALIFICATION = 4
MAX_BATCH = 4
RELAY_INTERVAL = 6
HISTORY_NAME = 'ACT_HISTORY.tar.gz.bin'
OWNER = 'lotus30'
AUTHORITY = 'USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016'

sys.path.insert(0, str(ROOT))


def read(path):
    return json.loads(Path(path).read_bytes())


def proof(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        size = 0
        for block in iter(lambda: stream.read(4 << 20), b''):
            size += len(block)
            digest.update(block)
    return dict(bytes=size, sha256=digest.hexdigest())


def put(path, value):
    with Path(path).open('x', encoding='utf8', newline='\n') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def reference(revision):
    assert type(revision) is int and 29 <= revision < 1000
    return f'{OWNER}/doastra-act-t4-fp32-native-20261104-{revision:03}'


def case(revision):
    assert type(revision) is int and 30 <= revision < 1000
    return ACT / f'continuation{revision - 27:03}'


def prepared(revision):
    return BASE029 if revision == 29 else case(revision) / ('prepared002' if revision == 30 else 'prepared001')


def acceptance_path(revision):
    return (ACT if revision == 29 else case(revision)) / f'ACCEPTANCE{revision:03}.json'


def accepted_status(revision):
    return f'ROOT_ACT{26 if revision == 29 else revision:03}_EXACT_TERMINAL_NATIVE_EPISODES_VERIFIED'


def transaction(revision):
    return (BASE029.parent if revision == 29 else case(revision)) / f'dispatch{revision:03}' / 'save'


def observer(revision):
    return case(revision) / f'observer{revision:03}'


def output(revision):
    return OUTPUTS / f'act{revision:03}_native_recovery001'


def require_running_allowed(revision):
    for folder in (ROOT, HERE, ACT, RECOVERY, LEGACY, case(revision), prepared(revision)):
        if (folder / 'STOP').exists():
            raise RuntimeError(f'STOP blocks ACT continuation: {folder}')


def eligible():
    from research.act_continuation_20261027.recovery351.evidence import ELIGIBLE
    assert len(ELIGIBLE) == 351 and set(UNKNOWN).isdisjoint(ELIGIBLE)
    return list(ELIGIBLE)


def acceptance_chain(end):
    """Validate order and per-batch accounting without claiming raw-byte acceptance."""
    units = eligible()
    accepted = LEGACY_COUNT
    records = []
    for rev in range(29, end + 1):
        path = acceptance_path(rev)
        record = read(path)
        identity = record['identity']
        assert record['status'] == accepted_status(rev) and record['remote_terminal_verified'], path
        assert (identity['ref'], identity['version']) == (reference(rev), 1)
        assert identity['provider_status'] in ('COMPLETE', 'ERROR', 'CANCELLED')
        assert record['contract_sha256'] == CONTRACT and record['original_unknown_no_replay'] == UNKNOWN
        completed = record['completed_units']
        assert 0 < len(completed) <= policy_for_revision(rev)['max_batch'] and completed == units[accepted:accepted + len(completed)]
        assert [commit['unit'] for commit in record['native_commits']] == completed
        accepted += len(completed)
        assert record['formal_partition_after'] == dict(
            accepted=INHERITED + accepted, unknown_no_replay=2, known_unexecuted=len(units) - accepted)
        assert record['known_qualification_queries_after'] == 52 + QUALIFICATION * (rev - 28)
        records.append((rev, record))
    return records


@contextmanager
def lock(path):
    """A process-owned lock. An exited owner leaves the file and releases the handle."""
    with Path(path).open('a+b') as stream:
        if stream.tell() == 0:
            stream.write(b'0')
            stream.flush()
        stream.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == 'nt':
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
