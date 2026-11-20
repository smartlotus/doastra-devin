import pytest
from manipulation_lab.cubeplace_acceptance import verify_cp1
from manipulation_lab.storage import ROOT, digest, file_hash, read_json


def test_summary_only_does_not_admit_training(tmp_path, monkeypatch):
    from manipulation_lab import cubeplace_acceptance
    monkeypatch.setattr(cubeplace_acceptance, 'inside', lambda p: p)
    freeze = ROOT / 'configs/cubeplace_memory_20261009/INITIAL_STATES.json'
    plan = read_json(freeze)['payload']
    contract = {'freeze_sha256': file_hash(freeze), 'jobs': [[r['id'], m] for r in plan['CP1'] for m in ('expert', 'replay')]}
    archive = tmp_path / 'source.zip'
    archive.write_bytes(b'fixture archive')
    import json
    (tmp_path / 'manifest.json').write_text(json.dumps({'identity': contract, 'identity_hash': digest(contract),
                                                      'source_archive_sha256': file_hash(archive)}))
    (tmp_path / 'CP1_RESULT.json').write_text('{"passed":true,"episodes":8}')
    with pytest.raises(ValueError, match='eight complete'):
        verify_cp1(tmp_path, freeze)
