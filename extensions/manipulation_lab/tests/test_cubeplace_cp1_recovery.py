import json
from pathlib import Path

import pytest

from manipulation_lab import cubeplace_cp1
from manipulation_lab.storage import ROOT, file_hash, read_json, digest


def test_serialized_schedule_passes_recovery_identity_before_lock(tmp_path, monkeypatch):
    freeze = ROOT / 'configs/cubeplace_memory_20261009/INITIAL_STATES.json'
    plan = read_json(freeze)['payload']
    archive = tmp_path / 'source.zip'
    archive.write_bytes(b'fixture')
    contract = {'code': {}, 'freeze_sha256': file_hash(freeze), 'max_seconds': 600,
                'jobs': [[r['id'], mode] for r in plan['CP1'] for mode in ('expert', 'replay')]}
    (tmp_path / 'manifest.json').write_text(json.dumps({'identity': contract, 'identity_hash': digest(contract),
                                                      'source_archive_sha256': file_hash(archive)}))
    monkeypatch.setattr(cubeplace_cp1, 'inside', lambda p: Path(p))
    monkeypatch.setattr(cubeplace_cp1, 'identity', lambda *args: {})
    monkeypatch.setattr(cubeplace_cp1, 'archive_dead_worker_lock', lambda *args: None)
    class ProbeLock:
        def __init__(self, *args):
            pass
        def __enter__(self):
            raise RuntimeError('Recovery identity passed; lock probe reached')
        def __exit__(self, *args):
            pass
    monkeypatch.setattr(cubeplace_cp1, 'RunLock', ProbeLock)
    with pytest.raises(RuntimeError, match='lock probe reached'):
        cubeplace_cp1.run_cp1(tmp_path, freeze, resume=True)
