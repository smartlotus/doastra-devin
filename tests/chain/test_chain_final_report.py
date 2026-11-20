"""CPU tests for the chain final report: absence must be written as absence.

The chain ends unattended, possibly on a halt or a not-admitted gate.  If the summary quietly turns
a missing artifact into a soft verdict, the record stops being evidence.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
import l1_chain_final_report as reporter  # noqa: E402


@pytest.fixture()
def sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(reporter, 'ROOT', tmp_path)
    monkeypatch.setattr(reporter, 'CHAIN_DIR', tmp_path / 'chain')
    monkeypatch.setattr(reporter, 'STATE_PATH', tmp_path / 'chain' / 'CHAIN_STATE.json')
    monkeypatch.setattr(reporter, 'STEPS_PATH', tmp_path / 'chain' / 'CHAIN_STEPS.json')
    monkeypatch.setattr(reporter, 'S1_ROOT', tmp_path / 'runs' / 's1')
    monkeypatch.setattr(reporter, 'S2_DECISION', tmp_path / 's2' / 'S2_DECISION.json')
    monkeypatch.setattr(reporter, 'S3_ADMISSION', tmp_path / 's3' / 'M01_ADMISSION.json')
    monkeypatch.setattr(reporter, 'S3_DECISION', tmp_path / 's3' / 'S3_DECISION.json')
    monkeypatch.setattr(reporter, 'S3_LICENSING', tmp_path / 's3' / 'M00_LICENSING.json')
    (tmp_path / 'chain').mkdir(parents=True)
    return tmp_path


def write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding='utf-8')


def test_missing_stages_are_not_observed_and_the_chain_is_not_complete(sandbox):
    payload = reporter.report()
    assert payload['chain_complete'] is False
    assert len(payload['not_observed']) == 5, payload['not_observed']
    for item in payload['stages']:
        assert item['status'] == 'NOT_OBSERVED'
        assert item['verdict'] is None
        assert 'no artifact' in item['reason']


def test_a_written_verdict_is_taken_from_the_artifact_and_follows_edits(sandbox):
    write(sandbox / 's2' / 'S2_DECISION.json', {'verdict': 'BASELINE_QUALIFIED',
                                                'scientific_verdict': 'POSITIVE_DEV'})
    payload = reporter.report()
    s2 = [item for item in payload['stages'] if item['stage'].startswith('S2')][0]
    assert s2['verdict'] == 'BASELINE_QUALIFIED'
    assert s2['facts']['scientific_verdict'] == 'POSITIVE_DEV'
    write(sandbox / 's2' / 'S2_DECISION.json', {'verdict': 'BASELINE_NOT_QUALIFIED_CLOSE_VERSION'})
    s2 = [item for item in reporter.report()['stages'] if item['stage'].startswith('S2')][0]
    assert s2['verdict'] == 'BASELINE_NOT_QUALIFIED_CLOSE_VERSION'


def test_technically_incomplete_is_reported_as_itself_not_as_a_negative(sandbox):
    write(sandbox / 's2' / 'S2_DECISION.json', {'verdict': 'TECHNICALLY_INCOMPLETE'})
    s2 = [item for item in reporter.report()['stages'] if item['stage'].startswith('S2')][0]
    assert s2['verdict'] == 'TECHNICALLY_INCOMPLETE'
    assert s2['verdict'] not in reporter.report()['end_states_considered_legal']


def test_frozen_closure_drift_is_written_into_the_report(sandbox):
    write(sandbox / 'runs' / 's1' / 'FREEZE.json',
          {'config': {'source_closure': {'files': {'src/spatial/x.py': 'deadbeef'}},
                      'budget': {'total_active_hours_cap': 15.0}}})
    (sandbox / 'src' / 'spatial').mkdir(parents=True, exist_ok=True)
    (sandbox / 'src' / 'spatial' / 'x.py').write_text('print(1)\n', encoding='utf-8')
    payload = reporter.report()
    assert payload['frozen_closure']['drift_count'] == 1
    assert payload['frozen_closure']['drift'] == ['src/spatial/x.py']


def test_markdown_says_absence_in_words_not_in_invented_numbers(sandbox):
    write(sandbox / 'runs' / 's1' / 'ANALYSIS.json', {'verdict': 'CLOSE_REPLICATION_AT_THIS_VERSION',
                                                     'primary_mean_dG_pp': -1.2})
    text = reporter.markdown(reporter.report())
    assert 'CLOSE_REPLICATION_AT_THIS_VERSION' in text
    assert 'NOT_OBSERVED' in text
    assert 'never converts a missing or technically incomplete stage' in text
    assert '0/40' not in text, 'a report must not imply observed cells it never read'


def test_report_files_are_written_only_when_asked(sandbox, capsys):
    reporter.main(['--print-only'])
    assert not (sandbox / 'chain' / 'CHAIN_FINAL.json').exists()
    capsys.readouterr()
    assert reporter.main(['--once']) == 0
    assert (sandbox / 'chain' / 'CHAIN_FINAL.json').is_file()
    assert (sandbox / 'chain' / 'CHAIN_FINAL.md').is_file()
    printed = capsys.readouterr().out
    assert 'chain_complete' in printed
    written = json.loads((sandbox / 'chain' / 'CHAIN_FINAL.json').read_text(encoding='utf-8'))
    assert written['chain_complete'] is False


def fill(sandbox, licenses_collection=False, decision=None):
    write(sandbox / 'chain' / 'CHAIN_STATE.json',
          {'chain_outcome': 'TERMINAL_METHOD_NOT_ADMITTED', 'chain_outcome_utc': 'now', 'steps': {}})
    write(sandbox / 'chain' / 'CHAIN_STEPS.json', {'authority': {'user_instruction': 'x'},
                                                   'steps': []})
    write(sandbox / 'runs' / 's1' / 'ANALYSIS.json',
          {'verdict': 'POSITIVE_DEV_REPLICATION', 'cost': {'total_hours': 7.1}})
    write(sandbox / 's2' / 'S2_DECISION.json', {'verdict': 'BASELINE_QUALIFIED',
                                                'scientific_verdict': 'POSITIVE_DEV'})
    write(sandbox / 's3' / 'M01_ADMISSION.json', {'verdict': 'METHOD_NOT_ADMITTED',
                                                  'blockers': ['synthetic']})
    write(sandbox / 's3' / 'M00_LICENSING.json', {'licenses_paired_collection': licenses_collection,
                                                  'rule': 'plan 03 section 14'})
    if decision:
        write(sandbox / 's3' / 'S3_DECISION.json', {'verdict': decision})


def m01_stage(payload):
    return [item for item in payload['stages'] if item['stage'].endswith('M01 pilot)')][0]


def test_a_pilot_cancelled_before_anything_was_bought_is_a_terminal_not_a_gap(sandbox):
    """The plan ends S3 at METHOD_NOT_ADMITTED before paying for collection; the summary must agree.

    Counting that as a missing stage would report a correctly finished three-stage program as
    incomplete, which is the inverse of the honesty rule this file exists to enforce.
    """
    fill(sandbox, licenses_collection=False)
    payload = reporter.report()
    stage = m01_stage(payload)
    assert stage['status'] == 'TERMINAL_NOT_LICENSED'
    assert stage['verdict'] == 'METHOD_NOT_ADMITTED'
    assert 'before any of its budget was spent' in stage['reason']
    assert payload['not_observed'] == [] and payload['chain_complete'] is True
    licensing = [item for item in payload['stages'] if 'licensing' in item['stage']][0]
    assert licensing['verdict'] is False, \
        "the licensing stage must report the boolean it stores, not an absent 'verdict' field"


def test_a_pilot_that_ran_is_read_from_the_stable_mirror_not_a_guessed_run_root(sandbox):
    fill(sandbox, licenses_collection=True, decision='CLOSE_METHOD_AT_THIS_VERSION')
    payload = reporter.report()
    stage = m01_stage(payload)
    assert stage['status'] == 'OBSERVED'
    assert stage['verdict'] == 'CLOSE_METHOD_AT_THIS_VERSION'
    assert stage['artifact'].endswith('S3_DECISION.json'), stage['artifact']


def test_licensing_true_without_a_decision_is_still_an_open_stage(sandbox):
    """A licence to collect is not a verdict: only the campaign's own artifact closes it."""
    fill(sandbox, licenses_collection=True)
    payload = reporter.report()
    assert m01_stage(payload)['status'] == 'NOT_OBSERVED'
    assert payload['chain_complete'] is False


def test_no_stage_is_reported_from_a_digest_named_run_root():
    """The M01 run root is only knowable after the freeze, so a path containing one is a bug."""
    source = (ROOT / 'scripts' / 'l1_chain_final_report.py').read_text(encoding='utf-8')
    assert 'l1_m01_method_pilot_' not in source, \
        "the reporter hardcodes a digest-named run root that cannot exist before the freeze"
