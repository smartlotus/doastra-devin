"""CPU fixture tests for the S1->S3 chain supervisor: it must gate, not guess.

The dangerous failure mode for an unattended chain is proceeding on a missing or wrong verdict,
so every test breaks the predecessor on purpose and asserts the chain refuses to advance.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
import l1_chain_s1_s2_s3 as chain  # noqa: E402


@pytest.fixture()
def sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(chain, 'ROOT', tmp_path)
    monkeypatch.setattr(chain, 'CHAIN_DIR', tmp_path / 'chain')
    monkeypatch.setattr(chain, 'STATE_PATH', tmp_path / 'chain' / 'CHAIN_STATE.json')
    monkeypatch.setattr(chain, 'LOG_PATH', tmp_path / 'chain' / 'CHAIN_LOG.txt')
    (tmp_path / 'chain').mkdir(parents=True, exist_ok=True)
    return tmp_path


def wait_step(tmp_path):
    return {'id': 's1_wait_analysis', 'argv': [],
            'poll_for_artifact': 'runs/s1/ANALYSIS.json', 'poll_for_field': 'verdict',
            'done_when': {'path': 'runs/s1/ANALYSIS.json', 'json_field': 'verdict'}}


def write_analysis(tmp_path, payload):
    path = tmp_path / 'runs' / 's1'
    path.mkdir(parents=True, exist_ok=True)
    (path / 'ANALYSIS.json').write_text(json.dumps(payload), encoding='utf-8')


def driver(tmp_path, body):
    path = tmp_path / 'drive.py'
    path.write_text(body, encoding='utf-8')
    return 'drive.py'


def test_missing_predecessor_never_dispatches_the_next_stage(sandbox):
    tmp = sandbox
    step_two = {'id': 's2', 'argv': [driver(tmp, 'raise SystemExit(0)')],
                'done_when': {'path': 's2/DECISION.json', 'json_field': 'verdict'}}
    assert chain.run_chain([wait_step(tmp), step_two], once=True) == 'WAITING_PREDECESSOR'
    assert not (tmp / 's2').exists()


def test_artifact_without_a_verdict_field_still_blocks(sandbox):
    tmp = sandbox
    write_analysis(tmp, {'watch_state': 'RUNNING'})
    assert chain.run_chain([wait_step(tmp)], once=True) == 'WAITING_PREDECESSOR'


def test_negative_verdict_satisfies_the_wait_without_changing_it(sandbox):
    tmp = sandbox
    write_analysis(tmp, {'verdict': 'CLOSE_REPLICATION_AT_THIS_VERSION'})
    outcome = chain.run_chain([wait_step(tmp)], once=True)
    assert outcome == 'CHAIN_STEPS_COMPLETE'
    state = chain.read_json(chain.STATE_PATH)
    entry = state['steps']['s1_wait_analysis']
    assert entry['status'] == 'ALREADY_DONE'
    assert entry['detail']['value'] == 'CLOSE_REPLICATION_AT_THIS_VERSION'


def test_stop_file_aborts_before_any_child(sandbox):
    tmp = sandbox
    write_analysis(tmp, {'verdict': 'POSITIVE_DEV_REPLICATION'})
    (tmp / 'STOP').write_text('halt', encoding='utf-8')
    step = {'id': 's2', 'argv': [driver(tmp, 'raise SystemExit(0)')], 'done_when': None}
    assert chain.run_chain([step], once=True) == 'ABORTED_STOP'
    assert 'argv' not in json.dumps(chain.read_json(chain.STATE_PATH)['steps']['chain'])


def test_absent_driver_is_a_block_not_a_crash(sandbox):
    tmp = sandbox
    write_analysis(tmp, {'verdict': 'POSITIVE_DEV_REPLICATION'})
    step = {'id': 's2', 'argv': ['no_such_driver.py'], 'done_when': None}
    assert chain.run_chain([step], once=True) == 'BLOCKED_MISSING_IMPLEMENTATION'


def test_zero_exit_without_the_terminal_artifact_halts(sandbox):
    tmp = sandbox
    write_analysis(tmp, {'verdict': 'POSITIVE_DEV_REPLICATION'})
    step = {'id': 's2', 'argv': [driver(tmp, 'raise SystemExit(0)')],
            'done_when': {'path': 's2/DECISION.json', 'json_field': 'verdict'}}
    assert chain.run_chain([step], once=True) == 'HALTED_NO_ARTIFACT_s2'


def test_failing_driver_halts_with_its_output(sandbox):
    tmp = sandbox
    write_analysis(tmp, {'verdict': 'POSITIVE_DEV_REPLICATION'})
    step = {'id': 's2', 'argv': [driver(tmp, 'import sys; sys.stderr.write("boom\\n"); '
                                             'raise SystemExit(4)')],
            'done_when': {'path': 's2/DECISION.json', 'json_field': 'verdict'}}
    assert chain.run_chain([step], once=True) == 'HALTED_AT_s2'
    assert 'boom' in json.dumps(chain.read_json(chain.STATE_PATH)['steps']['s2'])


def test_terminal_artifact_makes_the_stage_idempotent(sandbox):
    tmp = sandbox
    write_analysis(tmp, {'verdict': 'POSITIVE_DEV_REPLICATION'})
    (tmp / 's2').mkdir(parents=True)
    (tmp / 's2' / 'DECISION.json').write_text(json.dumps({'verdict': 'BASELINE_QUALIFIED'}),
                                              encoding='utf-8')
    step = {'id': 's2', 'argv': [driver(tmp, 'raise SystemExit(0)')],
            'done_when': {'path': 's2/DECISION.json', 'json_field': 'verdict'}}
    assert chain.run_chain([wait_step(tmp), step], once=True) == 'CHAIN_STEPS_COMPLETE'
    assert chain.read_json(chain.STATE_PATH)['steps']['s2']['status'] == 'ALREADY_DONE'


def test_unadmitted_stage_terminates_instead_of_spending_the_budget(sandbox):
    tmp = sandbox
    write_analysis(tmp, {'verdict': 'POSITIVE_DEV_REPLICATION'})
    admission = tmp / 'admission'
    admission.mkdir()
    (admission / 'M.json').write_text(json.dumps({'verdict': 'METHOD_NOT_ADMITTED'}), encoding='utf-8')
    step = {'id': 's3', 'argv': [driver(tmp, 'raise SystemExit(0)')],
            'requires_admitted': {'path': 'admission/M.json', 'json_field': 'verdict',
                                  'equals': ['METHOD_ADMITTED'],
                                  'record_status': 'TERMINAL_METHOD_NOT_ADMITTED'},
            'done_when': {'path': 's3/DECISION.json', 'json_field': 'verdict'}}
    assert chain.run_chain([step], once=True) == 'TERMINAL_METHOD_NOT_ADMITTED'
    assert not (tmp / 's3').exists(), 'an unadmitted stage must not launch its driver'
    (admission / 'M.json').write_text(json.dumps({'verdict': 'METHOD_ADMITTED'}), encoding='utf-8')
    assert chain.run_chain([step], once=True) == 'HALTED_NO_ARTIFACT_s3'


def test_missing_admission_file_counts_as_not_admitted(sandbox):
    tmp = sandbox
    write_analysis(tmp, {'verdict': 'POSITIVE_DEV_REPLICATION'})
    step = {'id': 's3', 'argv': [driver(tmp, 'raise SystemExit(0)')],
            'requires_admitted': {'path': 'nowhere/M.json', 'json_field': 'verdict',
                                  'equals': ['METHOD_ADMITTED'],
                                  'record_status': 'TERMINAL_METHOD_NOT_ADMITTED'},
            'done_when': None}
    assert chain.run_chain([step], once=True) == 'TERMINAL_METHOD_NOT_ADMITTED'


def test_a_hung_child_becomes_a_recorded_halt_not_a_dead_supervisor(sandbox, monkeypatch):
    import subprocess as sp
    tmp = sandbox
    write_analysis(tmp, {'verdict': 'POSITIVE_DEV_REPLICATION'})

    def explode(*args, **kwargs):
        raise sp.TimeoutExpired(cmd=['python', 'drive.py'], timeout=5, output=b'half a log line')
    monkeypatch.setattr(chain.subprocess, 'run', explode)
    step = {'id': 's2', 'argv': [driver(tmp, 'raise SystemExit(0)')], 'timeout_seconds': 5,
            'done_when': {'path': 's2/DECISION.json', 'json_field': 'verdict'}}
    assert chain.run_chain([step], once=True) == 'HALTED_AT_s2'
    detail = json.dumps(chain.read_json(chain.STATE_PATH)['steps']['s2'])
    assert 'TIMEOUT after 5' in detail and 'LAUNCHED_RC124' in detail


def retry_step(tmp):
    return {'id': 's2', 'argv': [driver(tmp, 'raise SystemExit(0)')], 'done_when': None,
            'retry': {'rc': [6], 'contains': ['BLOCKED_GPU_WINDOW'],
                      'wait_seconds': 1, 'max_attempts': 3}}


def test_transient_gpu_block_is_retried_then_proceeds(sandbox, monkeypatch):
    tmp = sandbox
    write_analysis(tmp, {'verdict': 'POSITIVE_DEV_REPLICATION'})
    calls = []

    def fake_launch(step):
        calls.append(1)
        return (6, '{"status": "BLOCKED_GPU_WINDOW"}') if len(calls) < 3 else (0, 'done')
    monkeypatch.setattr(chain, 'launch', fake_launch)
    monkeypatch.setattr(chain.time, 'sleep', lambda _s: None)
    assert chain.run_chain([retry_step(tmp)], once=True) == 'CHAIN_STEPS_COMPLETE'
    assert len(calls) == 3


def test_a_real_block_is_not_retried(sandbox, monkeypatch):
    tmp = sandbox
    write_analysis(tmp, {'verdict': 'POSITIVE_DEV_REPLICATION'})
    calls = []

    def fake_launch(step):
        calls.append(1)
        return 6, '{"status": "BLOCKED_AUTHORIZATION"}'
    monkeypatch.setattr(chain, 'launch', fake_launch)
    monkeypatch.setattr(chain.time, 'sleep', lambda _s: None)
    assert chain.run_chain([retry_step(tmp)], once=True) == 'HALTED_AT_s2'
    assert len(calls) == 1, 'a block the retry policy does not recognise must not be re-attempted'


def test_retry_gives_up_and_says_so(sandbox, monkeypatch):
    tmp = sandbox
    write_analysis(tmp, {'verdict': 'POSITIVE_DEV_REPLICATION'})
    calls = []

    def fake_launch(step):
        calls.append(1)
        return 6, 'BLOCKED_GPU_WINDOW'
    monkeypatch.setattr(chain, 'launch', fake_launch)
    monkeypatch.setattr(chain.time, 'sleep', lambda _s: None)
    assert chain.run_chain([retry_step(tmp)], once=True) == 'HALTED_RETRY_EXHAUSTED_s2'
    assert len(calls) == 3


def test_stop_during_a_retry_wait_aborts_the_chain(sandbox, monkeypatch):
    tmp = sandbox
    write_analysis(tmp, {'verdict': 'POSITIVE_DEV_REPLICATION'})

    def fake_launch(step):
        (tmp / 'STOP').write_text('halt', encoding='utf-8')
        return 6, 'BLOCKED_GPU_WINDOW'
    monkeypatch.setattr(chain, 'launch', fake_launch)
    monkeypatch.setattr(chain.time, 'sleep', lambda _s: None)
    assert chain.run_chain([retry_step(tmp)], once=True) == 'ABORTED_STOP'


def dead_predecessor_step(tmp):
    step = wait_step(tmp)
    step['predecessor_needles'] = ['l1_rc0_replication_v2_operations']
    return step


def test_a_dead_predecessor_without_a_verdict_is_announced_not_polled_forever(sandbox, monkeypatch):
    tmp = sandbox
    monkeypatch.setattr(chain, 'processes_matching', lambda needles: [])
    assert chain.run_chain([dead_predecessor_step(tmp)], once=True) == 'TERMINATED_WITHOUT_VERDICT'


def test_a_live_predecessor_still_waits(sandbox, monkeypatch):
    tmp = sandbox
    monkeypatch.setattr(chain, 'processes_matching', lambda needles: ['123 python -B dispatcher'])
    assert chain.run_chain([dead_predecessor_step(tmp)], once=True) == 'WAITING_PREDECESSOR'


def test_a_manual_pause_is_not_reported_as_a_dead_stage(sandbox, monkeypatch):
    tmp = sandbox
    (tmp / 'STOP').write_text('halt', encoding='utf-8')
    monkeypatch.setattr(chain, 'processes_matching', lambda needles: [])
    # the STOP branch is checked first, so the chain aborts cleanly instead of diagnosing a death
    assert chain.run_chain([dead_predecessor_step(tmp)], once=True) == 'ABORTED_STOP'


def test_a_non_whitelisted_verdict_with_a_dead_predecessor_is_terminal(sandbox, monkeypatch):
    tmp = sandbox
    write_analysis(tmp, {'verdict': 'INCOMPLETE'})
    step = dead_predecessor_step(tmp)
    # the real S1 step carries the whitelist; without it any value would look admissible
    step['poll_for_equals'] = ['POSITIVE_DEV_REPLICATION', 'CLOSE_REPLICATION_AT_THIS_VERSION']
    step['done_when']['equals'] = step['poll_for_equals']
    monkeypatch.setattr(chain, 'processes_matching', lambda needles: [])
    assert chain.run_chain([step], once=True) == 'TERMINATED_WITHOUT_ADMISSIBLE_VERDICT'


def test_a_technical_terminal_state_ends_the_stage_without_forfeiting_the_next(sandbox, monkeypatch):
    tmp = sandbox
    write_analysis(tmp, {'verdict': 'POSITIVE_DEV_REPLICATION'})
    launched = []

    def fake_launch(step):
        launched.append(step['id'])
        if step['id'] == 's2':
            return 5, 'TECHNICALLY_INCOMPLETE: only 3 of 4 models have receipts'
        return 0, 's3 reached its own gate'
    monkeypatch.setattr(chain, 'launch', fake_launch)
    monkeypatch.setattr(chain.time, 'sleep', lambda _s: None)
    steps = [{'id': 's2', 'argv': [driver(tmp, 'raise SystemExit(0)')], 'continue_on_rc': [4, 5],
              'done_when': {'path': 's2/DECISION.json', 'json_field': 'verdict'}},
             {'id': 's3', 'argv': [driver(tmp, 'raise SystemExit(0)')], 'done_when': None}]
    assert chain.run_chain(steps, once=True) == 'CHAIN_STEPS_COMPLETE'
    assert launched == ['s2', 's3'], 'the next stage must still reach its own gates'
    state = chain.read_json(chain.STATE_PATH)['steps']['s2']
    assert state['status'] == 'TERMINAL_RC5_CHAIN_CONTINUES'


def test_an_unlisted_failure_still_halts_immediately(sandbox, monkeypatch):
    tmp = sandbox
    write_analysis(tmp, {'verdict': 'POSITIVE_DEV_REPLICATION'})
    launched = []

    def fake_launch(step):
        launched.append(step['id'])
        return 1, 'unexpected crash'
    monkeypatch.setattr(chain, 'launch', fake_launch)
    steps = [{'id': 's2', 'argv': [driver(tmp, 'raise SystemExit(0)')], 'continue_on_rc': [4, 5],
              'done_when': None},
             {'id': 's3', 'argv': [driver(tmp, 'raise SystemExit(0)')], 'done_when': None}]
    assert chain.run_chain(steps, once=True) == 'HALTED_AT_s2'
    assert launched == ['s2'], 'an unlisted failure must not be walked past'


def test_a_park_step_never_dispatches_the_stage_behind_it(sandbox):
    tmp = sandbox
    write_analysis(tmp, {'verdict': 'POSITIVE_DEV_REPLICATION'})
    launched = []
    original = chain.launch

    def counting(step):
        launched.append(step['id'])
        return original(step)
    chain.launch = counting
    try:
        steps = [{'id': 's1_wait', 'argv': [],
                  'done_when': {'path': 'runs/s1/ANALYSIS.json', 'json_field': 'verdict'},
                  'poll_for_artifact': 'runs/s1/ANALYSIS.json', 'poll_for_field': 'verdict'},
                 {'id': 'park', 'argv': [], 'park_if_absent': 'release/S2',
                  'park_status': 'PARKED_AWAITING_MANUAL_S2',
                  'done_when': {'path': 'release/S2'}},
                 {'id': 's2', 'argv': [driver(tmp, 'raise SystemExit(0)')], 'done_when': None}]
        assert chain.run_chain(steps, once=True) == 'PARKED_AWAITING_MANUAL_S2'
        assert launched == [], 'a parked chain must not launch the next stage at all'
        (tmp / 'release').mkdir(parents=True)
        (tmp / 'release' / 'S2').write_text('released by hand', encoding='utf-8')
        assert chain.run_chain(steps, once=True) == 'CHAIN_STEPS_COMPLETE'
        assert launched == ['s2'], 'the release marker is what lets the chain carry on'
    finally:
        chain.launch = original


def test_occupied_gpu_is_a_wait_not_a_collision(sandbox, monkeypatch):
    tmp = sandbox
    write_analysis(tmp, {'verdict': 'POSITIVE_DEV_REPLICATION'})
    monkeypatch.setattr(chain, 'gpu_idle', lambda: (False, 'resident compute processes: 1'))
    step = {'id': 's2', 'argv': [driver(tmp, 'raise SystemExit(0)')], 'requires_idle_gpu': True,
            'done_when': {'path': 's2/DECISION.json', 'json_field': 'verdict'}}
    assert chain.run_chain([step], once=True) == 'WAITING_GPU'
    assert not (tmp / 's2').exists()


def test_a_boolean_licensing_gate_is_not_confused_with_a_string_verdict(sandbox):
    """M00 licensing stores ``true``/``false``, not a verdict word, so the gate must survive JSON bools.

    A gate that only worked for strings would read Python ``False`` as "not one of ['...']" by
    accident and look correct while a real ``true`` could never open the step.
    """
    tmp = sandbox
    (tmp / 'm00').mkdir()
    gate = {'path': 'm00/LICENSING.json', 'json_field': 'licenses_paired_collection',
            'equals': [True], 'record_status': 'TERMINAL_METHOD_NOT_ADMITTED'}
    step = {'id': 's3_collect', 'argv': [driver(tmp, 'raise SystemExit(0)')],
            'requires_admitted': gate, 'done_when': {'path': 's3/DECISION.json'}}
    (tmp / 'm00' / 'LICENSING.json').write_text(
        json.dumps({'licenses_paired_collection': False}), encoding='utf-8')
    assert chain.run_chain([step], once=True) == 'TERMINAL_METHOD_NOT_ADMITTED'
    assert not (tmp / 's3').exists(), 'a not-licensed collection must not launch its driver'
    (tmp / 'm00' / 'LICENSING.json').write_text(
        json.dumps({'licenses_paired_collection': True}), encoding='utf-8')
    assert chain.run_chain([step], once=True) == 'HALTED_NO_ARTIFACT_s3_collect'


REPO = Path(__file__).resolve().parents[2]


def test_every_verdict_the_drivers_can_emit_is_whitelisted_by_the_step_that_waits_on_it():
    """A verdict the analyser can return but the chain does not accept strands the whole program.

    S1's analyser can emit ``DATA_INSUFFICIENT`` and S3's can emit ``CLOSE_METHOD_AT_THIS_VERSION`` -
    the plan's own negative result for a method that fails its gate - and neither was on the whitelist
    its step waits for, while S3's list carried ``CLOSE_CANDIDATE_NEGATIVE_RESULT``, a label from RC1
    that this driver can never produce.  The sets are read back out of the drivers' own source so this
    pairing cannot drift again.
    """
    import importlib.util
    import inspect
    import re

    from research.generalization import m01_method_pilot_v1 as s3_protocol
    from research.generalization import rc0_replication_v2 as s1_protocol

    steps = {step['id']: step for step in json.loads(
        (REPO / 'reports' / 'l1_s1_s2_s3_chain_20261001' / 'CHAIN_STEPS.json')
        .read_text(encoding='utf-8'))['steps']}

    s1_wait = steps['s1_wait_analysis']['done_when']
    assert sorted(s1_wait['equals']) == sorted(s1_protocol.VERDICTS)
    assert steps['s1_wait_analysis']['poll_for_equals'] == s1_wait['equals'], \
        "the poll list and the handoff list are two consumers of one rule and must not diverge"

    spec = importlib.util.spec_from_file_location(
        's3_ops_for_verdict_audit',
        str(REPO / 'scripts' / 'l1_m01_method_pilot_v1_operations.py'))
    ops = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ops)
    body = inspect.getsource(ops.analyse)
    emitted = set(re.findall(r'verdict\s*=\s*\(?\s*"([A-Z][A-Z_]{4,})"', body))
    emitted |= set(re.findall(r'else\s+"([A-Z][A-Z_]{4,})"', body))
    if re.search(r'verdict\s*=\s*protocol\.METHOD_NOT_ADMITTED', body):
        emitted.add(s3_protocol.METHOD_NOT_ADMITTED)
    # positive control: three of these sit in syntactic positions a naive sweep misses, and an
    # extraction that found none of them would certify any whitelist
    for expected in ('CLOSE_METHOD_AT_THIS_VERSION', 'OBSERVED_HOME_TRADEOFF',
                     'CAMPAIGN_INCOMPLETE', 'POSITIVE_DEV_SIGNAL'):
        assert expected in emitted, f"the verdict sweep missed {expected} in the analyser itself"
    accepted = set(steps['s3_method_pilot_campaign']['done_when']['equals'])
    assert emitted - accepted - {'CAMPAIGN_INCOMPLETE'} == set(), \
        f"the S3 analyser can emit {sorted(emitted - accepted)} that its step will not accept"
    assert 'CAMPAIGN_INCOMPLETE' not in accepted, \
        "an unfinished campaign is not a verdict and must not hand off"
    for unreachable in (set(s3_protocol.VERDICTS) | {'CLOSE_CANDIDATE_NEGATIVE_RESULT'}) - emitted:
        assert unreachable not in accepted, f"{unreachable} is not producible by this driver"


def test_shipped_step_table_supplies_every_input_it_gates_on():
    """The step table is data, so it needs a coverage test of its own: nothing may gate on or run
    against an input no earlier step produces and nothing on disk already holds.

    This is the check that finds a missing minting step - a campaign argv naming a ticket that no
    step writes is invisible to every other test here, and would surface at 04:00 as a halt.
    """
    steps = json.loads((REPO / 'reports' / 'l1_s1_s2_s3_chain_20261001'
                        / 'CHAIN_STEPS.json').read_text(encoding='utf-8'))['steps']
    produced: dict[str, int] = {}
    problems = []
    for index, step in enumerate(steps):
        gate = step.get('requires_admitted')
        if gate:
            path = gate['path']
            if path in produced and produced[path] >= index:
                problems.append(f"{step['id']} gates on {path} produced only at step "
                                f"{produced[path]}")
            elif path not in produced and not (REPO / path).is_file():
                problems.append(f"{step['id']} gates on {path}, which no earlier step writes and "
                                'which is not on disk')
        argv = step.get('argv') or []
        if argv and not (REPO / argv[0]).is_file():
            problems.append(f"{step['id']} would run {argv[0]}, which does not exist")
        for argument in argv[1:]:
            if argument.startswith(('-', ' --')) or ' ' in argument:
                continue
            if argument.startswith(('reports/', 'runs/', 'extensions/')) \
                    and argument not in produced and not (REPO / argument).is_file():
                problems.append(f"{step['id']} passes {argument} on the command line, but no earlier "
                                'step produces it and it is not on disk')
        done = (step.get('done_when') or {}).get('path')
        if done:
            produced.setdefault(done, index)
        park = step.get('park_if_absent')
        if park:
            produced.setdefault(park, index)
    assert problems == []


def test_a_refusal_the_plan_defines_as_an_end_state_is_not_reported_as_a_broken_chain(sandbox):
    """`--bind` and `--make-freeze` exit 3/6 when pair material or the difference review is short.

    That is plan 03 section 14's own terminal, `METHOD_NOT_ADMITTED`.  Reported as
    ``HALTED_AT_s3_bind`` it reads like an engineering failure at 04:00, which is precisely the
    confusion between technical state and scientific outcome this chain keeps being asked to stop
    making - so both directions are pinned: a listed code terminates with the plan's word, an
    unlisted code still halts.
    """
    tmp = sandbox
    write_analysis(tmp, {'verdict': 'POSITIVE_DEV_REPLICATION'})
    step = {'id': 's3_bind', 'argv': [driver(tmp, 'raise SystemExit(3)')],
            'terminal_rc': {'rc': [3], 'status': 'TERMINAL_METHOD_NOT_ADMITTED'},
            'done_when': {'path': 's3/BIND_RECEIPT.json'}}
    assert chain.run_chain([step], once=True) == 'TERMINAL_METHOD_NOT_ADMITTED'
    recorded = chain.read_json(chain.STATE_PATH)['steps']['s3_bind']['status']
    assert recorded == 'TERMINAL_METHOD_NOT_ADMITTED'

    unlisted = {'id': 's3_freeze', 'argv': [driver(tmp, 'raise SystemExit(4)')],
                'terminal_rc': {'rc': [3, 6], 'status': 'TERMINAL_METHOD_NOT_ADMITTED'},
                'done_when': None}
    assert chain.run_chain([unlisted], once=True) == 'HALTED_AT_s3_freeze'


def test_the_shipped_table_marks_the_s3_refusals_as_terminals_and_the_machine_block_as_transient():
    """The drivers' real exit codes, read back off the table: 3/6 terminal, 7 retryable."""
    steps = {step['id']: step for step in json.loads(
        (REPO / 'reports' / 'l1_s1_s2_s3_chain_20261001' / 'CHAIN_STEPS.json')
        .read_text(encoding='utf-8'))['steps']}
    assert steps['s3_bind']['terminal_rc']['rc'] == [3]
    assert steps['s3_freeze']['terminal_rc']['rc'] == [3, 6]
    for step_id in ('s3_bind', 's3_freeze'):
        assert steps[step_id]['terminal_rc']['status'] == 'TERMINAL_METHOD_NOT_ADMITTED'
    retry = steps['s3_paired_collection']['retry']
    assert 7 in retry['rc'] and 'BLOCKED_MACHINE' in retry['contains'], \
        "the collection driver reports a busy GPU as rc 7/BLOCKED_MACHINE, not rc 6"


def test_every_scientific_stage_accepts_the_whole_verdict_set_of_its_own_protocol():
    """S1 and S2 each had a whitelist of only the *interesting* verdicts.

    S2's decision file stores the engineering state in `verdict` and the direction in
    `scientific_verdict`, so `TECHNICALLY_INADMISSIBLE` and `DATA_INSUFFICIENT` are things it can end
    on honestly - and with them missing, the chain reported a missing artifact instead of a verdict.
    Reading the sets straight off the frozen modules means adding a verdict cannot silently strand the
    stage that waits on it.
    """
    from research.generalization import cubeplace_competence_v2 as s2_protocol
    from research.generalization import rc0_replication_v2 as s1_protocol

    steps = {step['id']: step for step in json.loads(
        (REPO / 'reports' / 'l1_s1_s2_s3_chain_20261001' / 'CHAIN_STEPS.json')
        .read_text(encoding='utf-8'))['steps']}
    for step_id, protocol in (('s1_wait_analysis', s1_protocol),
                              ('s2_cost_probe_and_campaign', s2_protocol)):
        done = steps[step_id]['done_when']
        assert done['json_field'] == 'verdict', step_id
        assert sorted(done['equals']) == sorted(protocol.VERDICTS), (
            f"{step_id} accepts {sorted(done['equals'])} but its protocol can emit "
            f"{sorted(protocol.VERDICTS)}")


def test_a_judgment_is_recomputed_every_pass_while_evidence_is_cached_once(sandbox):
    """`done_when` means "this artifact is evidence, do not redo it" - which is wrong for a verdict.

    The M00 licensing step originally carried one, so once `M00_LICENSING.json` existed the step was
    skipped forever and today's NOT_DISTINCT answer would have been read as truth on the day a reading
    flipped the review.  A judgment step must therefore have no `done_when` at all, and this pins the
    difference behaviourally rather than by string.
    """
    tmp = sandbox
    counter = tmp / 'count.txt'
    body = ("import pathlib; p = pathlib.Path(%r); "
            "p.write_text(str(len(p.read_text().splitlines()) + 1) if p.exists() else '1'); "
            "pathlib.Path(%r).write_text('{}')" % (str(counter), str(tmp / 'pointer.json')))
    judgment = {'id': 'licensing', 'argv': [driver(tmp, body)], 'done_when': None}
    evidence = {'id': 'freeze', 'argv': [driver(tmp, body)],
                'done_when': {'path': 'pointer.json'}}
    for _ in range(2):
        assert chain.run_chain([judgment], once=True) == 'CHAIN_STEPS_COMPLETE'
    assert counter.read_text().strip() == '2', \
        "a judgment step ran only once, so its verdict is being cached as evidence"
    counter.unlink()
    (tmp / 'pointer.json').unlink()
    for _ in range(2):
        assert chain.run_chain([evidence], once=True) == 'CHAIN_STEPS_COMPLETE'
    assert counter.read_text().strip() == '1', \
        "an evidence step re-ran; measured receipts and freezes must not be recomputed"


def test_the_shipped_table_treats_only_verdicts_as_recomputing():
    """The rule the table itself has to keep: verdicts recompute, artifacts are cached."""
    steps = {step['id']: step for step in json.loads(
        (REPO / 'reports' / 'l1_s1_s2_s3_chain_20261001' / 'CHAIN_STEPS.json')
        .read_text(encoding='utf-8'))['steps']}
    for step_id in ('s3_difference_review_check', 's3_admission'):
        assert steps[step_id].get('done_when') is None, f"{step_id} caches a judgment"
    for step_id in ('s2_cost_probe', 's2_cohort_collection', 's2_cost_probe_and_campaign',
                    's3_paired_collection', 's3_bind', 's3_freeze', 's3_mint_launch_authorization',
                    's3_method_pilot_campaign'):
        assert (steps[step_id].get('done_when') or {}).get('path'), f"{step_id} lost its artifact"
