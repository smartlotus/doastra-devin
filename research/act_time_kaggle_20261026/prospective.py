"""Finite prospective qualification, distinct from the consumed R0 prefix.

Explicit call only: no science/provider work at import. Linux alarm is mandatory.
The unchanged original36 contract is never edited or substituted.
"""
import importlib.util
from pathlib import Path
import signal
import sys
import time
from research.act_time_20261021.formal_contract import digest, file_sha, read
from research.act_time_20261021.formal_ledger import durable_new
from research.act_time_20261021.formal_evaluate import event_writer, preflight
from research.act_time_kaggle_20261026.prepare import CONTRACT_ID, EXPECTED_PYTHON


def validate_plan(plan, contract, boot_id):
    if (plan.get('id') != 'ACTTIME-KAGGLE-PROSPECTIVE-QUALIFICATION-20261026-001'
            or plan.get('contract_identity') != digest(contract) or digest(contract) != CONTRACT_ID
            or plan.get('model_loads') != 1 or plan.get('neural_queries') != 3
            or plan.get('wall_seconds') != 300 or plan.get('native_wall_seconds') != 180
            or plan.get('formal_episodes') != 0 or plan.get('optimizer_updates') != 0
            or plan.get('fixture_root') != 2036102999 or plan.get('queries_per_arm') != 1
            or plan.get('served_actions_executed_on_native') != 0
            or plan.get('historical_loads_preserved') != 2 or plan.get('retry') is not False):
        raise ValueError('Prospective finite scope differs')
    if not boot_id:
        raise ValueError('Actual new boot identity required')


def run(root, contract_path, output, plan_path, boot_id, publisher):
    """Return the one qualified model for immediate same-boot formal execution.

    This is not a launcher. Actual GPU/native execution is forbidden until root
    supplies its live provider/access admission and invokes this explicitly.
    """
    root, output = Path(root).resolve(), Path(output).resolve()
    contract = preflight(contract_path, root)
    plan = read(plan_path)
    validate_plan(plan, contract, boot_id)
    if publisher.prefix != plan['id'] or output.name != plan['id']:
        raise ValueError('One stable prospective output and provider generation identity required')
    if sys.version != EXPECTED_PYTHON or sys.platform != 'linux':
        raise ValueError('Original exact Linux interpreter required')
    if output.exists():
        raise FileExistsError('Prospective identity already consumed; no retry')
    # Preserve an existing outer deadline rather than resetting its budget.
    prior_delay, prior_interval = signal.getitimer(signal.ITIMER_REAL)
    prior_handler = signal.getsignal(signal.SIGALRM)
    start = time.monotonic()
    def expired(signum, frame):
        raise TimeoutError('Prospective qualification finite wall exhausted')
    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, min(300, prior_delay) if prior_delay else 300)
    try:
        output.mkdir(parents=True, exist_ok=False)
        durable_new(output / 'OPEN.json', dict(plan_sha256=file_sha(plan_path),
                    contract_identity=digest(contract), boot_id=boot_id, historical_loads_preserved=2))
        durable_new(output / 'OPEN_PROVIDER.json', publisher.put(output / 'OPEN.json', 'prospective-open'))
        from research.act_time_20261021.formal_model import load
        event, model_counts = event_writer(output / 'MODEL_EVENTS.jsonl', {'model_load_entered': 1})
        model, stats, identity = load(contract, root, event)
        source_plan = read(root / contract['bindings']['qualification_plan']['path'])
        source = root / 'qualification_source'
        package = source / 'fixture_package'
        sys.path.insert(0, str(source)); sys.path.insert(0, str(package)); sys.path.insert(0, str(root))
        gate_path = root / source_plan['source_gate']
        if file_sha(gate_path) != source_plan['source_gate_sha256']:
            raise ValueError('Original native gate source differs')
        spec = importlib.util.spec_from_file_location('acttime_prospective_gate', gate_path)
        gate = importlib.util.module_from_spec(spec); spec.loader.exec_module(gate)
        # Same finite measurement procedure, separately registered identity/cost.
        status = gate.run(package, output / 'native', source_plan['source_contract'], time.time() + 180)
        if status != 'PASS_PRODUCTION_OBSERVATION_REPLAY_NOT_DATASET_ADMISSION':
            raise ValueError('New environment native observation qualification failed')
        import numpy as np
        import torch
        from scripts.colab_cli_20261020 import saved_timing_native as loader
        from research.pusht_act_pool_20261021.portable_unit.vendor_data import observation_numpy
        from research.pusht_act_pool_20261021.portable_unit.vendor_act import tensor_digest
        from research.act_time_20261021.serving import ARMS, Serving
        _, trace, frames = loader.load_fixture(package / 'qualification_fixture.tar', source_plan['source_contract']['fixture_sha256'])
        inputs = observation_numpy(frames[0]['pixels'], np.asarray(trace['states'][0]['joint_state'], np.float32), stats)
        batch = {k: torch.from_numpy(v[None]).to('cuda') for k, v in inputs.items()}
        before = tensor_digest(model.state_dict())
        event, counts = event_writer(output / 'NEURAL_EVENTS.jsonl', {'query_entered': 3})
        arms = {}
        for arm in ARMS:
            serving = Serving(model, arm, identity, stats['action'], event_sink=event)
            try:
                serving.reset(plan['id'] + ':' + arm, 1000)
                row = serving.step(batch)
                if row['query_count'] != 1 or any(x['s'] != 0 or x['j'] != 0 for x in row['contributions']):
                    raise ValueError('Prospective serving state crossed arm boundary')
                arms[arm] = dict(row=row, predictions=serving.predictions, executed_on_native=False)
            finally:
                serving.close()
        if counts.get('query_entered') != 3 or counts.get('query_returned') != 3 or tensor_digest(model.state_dict()) != before:
            raise ValueError('Prospective query budget or model identity differs')
        result = dict(status='PROSPECTIVE_QUALIFICATION_PASS', plan_id=plan['id'],
                      plan_sha256=file_sha(plan_path), contract_identity=digest(contract),
                      boot_id=boot_id, model_identity=identity, counts=counts, model_counts=model_counts,
                      arms=arms, source_result_sha256=file_sha(output / 'native/RESULT.json'),
                      formal_episodes=0, optimizer_updates=0, historical_loads_preserved=2)
        durable_new(output / 'RESULT.json', result)
        durable_new(output / 'RESULT_PROVIDER.json', publisher.put(output / 'RESULT.json', 'prospective-result'))
        return model, stats, identity, result
    except BaseException as exc:
        if output.exists() and not (output / 'FAILURE.json').exists():
            durable_new(output / 'FAILURE.json', dict(status='CLOSED_NO_RETRY_PRESERVE_UNKNOWN', error_type=type(exc).__name__, boot_id=boot_id))
        raise
    finally:
        elapsed = time.monotonic() - start
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, prior_handler)
        if prior_delay:
            signal.setitimer(signal.ITIMER_REAL, max(0.000001, prior_delay - elapsed), prior_interval)
