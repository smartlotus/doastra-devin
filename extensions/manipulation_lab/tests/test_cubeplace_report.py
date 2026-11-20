from manipulation_lab import cubeplace_report, storage
from manipulation_lab.cubeplace_statistics import summarize, SEEDS


def test_negative_report_keeps_missing_and_unexecuted_confirmation(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, 'inside', lambda p: p)
    monkeypatch.setattr(cubeplace_report, 'inside', lambda p: p)
    rows = [{'initial_id': i, 'optimizer_seed': s, 'arm': a, 'status': 'eligible', 'success': False}
            for i in range(20) for s in SEEDS for a in ('A', 'B')]
    result = summarize(rows, range(20))
    result['initial_freeze_sha256'] = 'fixture'
    cubeplace_report.write_report(tmp_path, result)
    text = (tmp_path / 'SUPPLEMENTARY_RESULTS.md').read_text()
    assert 'has not been executed' in text
    assert 'No automatic expansion' in text
    assert 'not treated as policy failures' in text
