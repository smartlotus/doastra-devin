"""5000-update orchestration: admission -> qualification/Base12 -> scheduled training.

The 250 adapter is not edited.  This module composes the same frozen pieces (Base
prepare, native qualification, CommonData, Pi0Backend, Checkpoints transaction
protocol, Proofs/writer) with the v2 loop, an eight-point schedule, an evaluation at
every scheduled checkpoint, and a wired resume.
"""
from __future__ import annotations

from collections import Counter
import os
from pathlib import Path
import sys
import time

from . import UPDATES_5000
from .admission_5000 import validate
from .engine_integrity import check_engine
from .engine_v2 import append_jsonl, run as train
from .gate import digest, read_json, sha_path, write_json_replace
from .reporting import write_all
from .schedule import CosineScheduler, evaluation_caps
from .state_v2 import CheckpointsV2, ErrorCounter, REAL


def eval_name(step):
    return 'eval_step' + str(step).zfill(4)


def _receipt_meta(path, identity):
    receipt = read_json(path)
    if receipt.get('status') != 'COMMITTED' or receipt.get('identity') != identity:
        raise ValueError('Checkpoint receipt identity/status differs')
    return receipt


def _episode_row(unit, checkpoint_sha, identity):
    result_path = Path(unit) / 'RESULT.json'
    closed_path = Path(unit) / 'CLOSED.json'
    if not result_path.is_file():
        return dict(episode_id=(Path(unit).name), status='MISSING', success=False,
                    action_error='UNAVAILABLE', model_sha256=checkpoint_sha,
                    config_sha256=identity['config_sha256'],
                    identity_sha256=digest(identity))
    result = read_json(result_path)
    states = result.get('states') if isinstance(result.get('states'), list) else []
    final = states[-1] if states else {}
    dxy_values = [state.get('dxy') for state in states
                  if isinstance(state, dict) and isinstance(state.get('dxy'), (int, float))]
    row = dict(
        episode_id=str(result.get('root')) + ':' + str(result.get('condition')),
        root=result.get('root'), condition=result.get('condition'),
        status=result.get('status'), success=result.get('success') is True,
        reason=result.get('reason'),
        action_error=dict(
            final_dxy=final.get('dxy', 'UNAVAILABLE'),
            final_yaw_deg=final.get('yaw_error_deg', 'UNAVAILABLE'),
            min_dxy=(min(dxy_values) if dxy_values else 'UNAVAILABLE'),
            controls_completed=result.get('controls_completed', 'UNAVAILABLE'),
            queries=result.get('queries', 'UNAVAILABLE')),
        initial_fingerprint=result.get('initial_fingerprint'),
        model_sha256=checkpoint_sha, config_sha256=identity['config_sha256'],
        identity_sha256=digest(identity),
        result_sha256=sha_path(result_path),
        closed_sha256=sha_path(closed_path) if closed_path.is_file() else 'UNAVAILABLE')
    return row


def _publish_unit(proofs, unit, expected, paired, errors, step):
    from research.pi0_min_train_20261021.science_next.durable import write

    result_path, closed_path = unit / 'RESULT.json', unit / 'CLOSED.json'
    if not result_path.is_file() or not closed_path.is_file():
        raise ValueError('Evaluation unit did not close: ' + unit.as_posix())
    result = read_json(result_path)
    closed = read_json(closed_path)
    if closed.get('result_sha256') != sha_path(result_path) or \
            closed.get('status') != result.get('status'):
        raise ValueError('Evaluation unit CLOSED differs: ' + unit.as_posix())
    if (paired is not None and result.get('initial_fingerprint') != paired
            and result.get('status') in ('VALID_SUCCESS', 'VALID_FAILURE', 'INVALID')):
        result = dict(result, status='INVALID', success=False,
                      reason='PAIRED_FINGERPRINT_MISMATCH')
        write(unit / 'PAIRED_MISMATCH.json', dict(expected=paired,
                                                  actual=result.get('initial_fingerprint')),
              replace=True)
    if result.get('status') in ('VALID_SUCCESS', 'VALID_FAILURE', 'INVALID'):
        return proofs.unit(unit, expected)
    if result.get('status') == 'UNKNOWN':
        errors.add('EVALUATION_UNKNOWN', eval_name(step), update=step,
                   detail=result.get('error_type'))
    else:
        errors.add('EVALUATION_UNEXPECTED_STATUS', eval_name(step), update=step,
                   detail=str(result.get('status')))
    receipt_path = unit / 'PROVIDER_COMMITTED.json'
    if not receipt_path.is_file():
        items = [proofs.publish(unit / name, 'evaluation_unit')
                 for name in ('RESULT.json', 'CLOSED.json', 'EVENTS.jsonl')]
        write(receipt_path, dict(identity=proofs.identity, execution_kind=proofs.kind,
                                 files=items, retained_status=result.get('status')),
              replace=True)
    proofs.validate_files(read_json(receipt_path)['files'])
    return result


def evaluate(proofs, step, name, world, server, identity, gate, boundary, paired,
             checkpoint_sha, errors):
    from research.pi0_min_train_20261021.science_next.durable import run_unit

    directory = proofs.root / name
    if (directory / 'COMMITTED.json').is_file():
        return proofs.load_phase(name)
    if directory.exists():
        record = dict(status='INCOMPLETE_RETAINED', step=step, endpoint=name,
                      epoch=time.time(), note='an opened evaluation is never recomputed')
        write_json_replace(directory / 'INCOMPLETE.json', record)
        errors.add('EVALUATION_INCOMPLETE_ON_RESUME', name, update=step)
        return record
    directory.mkdir(exist_ok=False)
    write_json_replace(directory / 'OPENED.json', dict(identity=identity, endpoint=name,
                                                       step=step, epoch=time.time()))
    rows, files = [], [directory / 'OPENED.json']
    for root in gate.roots:
        for condition, delta in gate.conditions.items():
            boundary.before_phase()
            unit = directory / (str(root) + '_' + condition)
            expected = dict(identity, endpoint=name)
            paired_value = None if paired is None else paired.get(
                str(root) + '_' + condition)
            run_unit(unit, expected, world, server, root=root, delta=delta,
                     inference_seed=root + 1000000 + 7101, bounds=(
                         gate.contract['evaluation']['envelope']['low'],
                         gate.contract['evaluation']['envelope']['high']),
                     paired_initial=paired_value)
            result = _publish_unit(proofs, unit, expected, paired_value, errors, step)
            row = _episode_row(unit, checkpoint_sha, identity)
            if paired_value is not None and result.get('initial_fingerprint') != paired_value:
                row['status'] = 'INVALID'
                row['success'] = False
                row['reason'] = 'PAIRED_FINGERPRINT_MISMATCH'
            rows.append(row)
            append_jsonl(directory / 'EVAL_ROWS.jsonl', row)
            files.extend(unit / name for name in
                         ('RESULT.json', 'CLOSED.json', 'EVENTS.jsonl', 'PROVIDER_COMMITTED.json'))
    statuses = Counter(str(row.get('status')) for row in rows)
    result = dict(endpoint=name, step=step, n=len(rows), rows=rows,
                  successes=sum(1 for row in rows if row.get('success') is True),
                  statuses=dict(statuses), paired_initial=paired is not None,
                  model_sha256=checkpoint_sha, config_sha256=identity['config_sha256'],
                  identity_sha256=digest(identity), completed_epoch=time.time())
    proofs.seal(name, files + [directory / 'EVAL_ROWS.jsonl'], result)
    return proofs.load_phase(name)


def _integrated_qualification_5000(package, output, observation_contract, backend_binding,
                                   identity, deadline, server_factory, caps):
    """The frozen gate/prefix composition with 5000-sized declared caps."""
    from research.pi0_min_train_20261021.science_next.durable import (
        Ledger, observation_qualification, qualify_prefix, write)
    from research.pi0_min_train_20261021.science_next.native import construct_world

    policy = backend_binding['action_policy']
    if policy['status'] != 'R0_ACCEPTED_EXPERT_ENVELOPE_DEVELOPMENT_ONLY':
        raise ValueError('Action policy is not bound to accepted scope')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write(output / 'OPENED.json', dict(identity=identity, epoch=time.time()))
    write(output / 'EVALUATION_CAPS.json', caps)
    world = ledger = None
    sys.path.insert(0, str(Path(package).resolve()))
    try:
        observation_qualification(package, output / 'observation49',
                                  observation_contract, deadline)
        ledger = Ledger(output / 'EVALUATION_LEDGER.json', caps, deadline)
        world = construct_world(package, backend_binding, ledger)
        write(output / 'MODEL_CONSTRUCTION_ENTERED.json', dict(epoch=time.time()))
        server = server_factory()
        cfg = server.policy.config
        if (cfg.chunk_size, cfg.n_action_steps, cfg.num_inference_steps) != (16, 6, 10):
            raise ValueError('pi0 serving configuration differs')
        write(output / 'MODEL_CONSTRUCTION_RETURNED.json', dict(epoch=time.time()))
        result = qualify_prefix(output / 'prefix6', identity, world, server, root=2036305999,
                                inference_seed=2036305999 + 1000000 + 7101,
                                bounds=(policy['low'], policy['high']))
        write(output / 'RESULT.json', dict(status='AMD_5000_QUALIFICATION_COMPLETE_NOT_SCIENCE',
                                           observation49='PASS', prefix6=result['status'],
                                           identity=identity, caps=caps))
        return world, server, ledger
    except BaseException as error:
        if world is not None:
            try:
                world.close()
            except BaseException as close_error:
                write(output / 'TEARDOWN_ERROR.json',
                      dict(error_type=type(close_error).__name__))
        if ledger is not None:
            ledger.persist()
        write(output / 'FAILED.json', dict(status='QUALIFICATION_FAILED_NO_SCIENCE',
                                           error_type=type(error).__name__,
                                           identity=identity))
        raise
    finally:
        sys.path.pop(0)


def _open_resume_world(root, runroot, binding, base, data, boundary, schedule, gate,
                       attempt_id):
    from research.pi0_min_train_20261021.science_next.adapter import Server
    from research.pi0_min_train_20261021.science_next.durable import Ledger
    from research.pi0_min_train_20261021.science_next.native import construct_world

    remaining = [step for step in schedule
                 if not (runroot / eval_name(step) / 'COMMITTED.json').is_file()]
    caps = evaluation_caps(gate, remaining or [0])
    directory = runroot / 'RESUME_LEDGERS'
    directory.mkdir(parents=True, exist_ok=True)
    ledger = Ledger(directory / ('ledger_' + attempt_id + '.json'), caps,
                    boundary.deadline())
    boundary.follow_credentials(ledger)
    world = construct_world(root, read_json(root / 'BACKEND_BINDING.json'), ledger)
    write_json_replace(directory / ('WORLD_' + attempt_id + '.json'), dict(
        epoch=time.time(), attempt=attempt_id, caps=caps, remaining_schedule=remaining,
        note='evaluation-only World for a resumed attempt; qualification not replayed'))
    server = Server(base['model'], data.stats, base['processor'].tokenizer, 'cuda')
    return world, server, ledger


def execute(root, binding_path, contract_path, data_binding_path, source_manifest_path, *,
            updates, schedule, resume=False, resume_receipt=None, attempt_id=None):
    if sys.platform != 'linux':
        raise RuntimeError('Linux only before model imports')
    root = Path(root).resolve()
    admitted = validate(root, binding_path, contract_path, data_binding_path,
                        source_manifest_path)
    gate, identity = admitted['gate'], admitted['identity']
    source_manifest = admitted['source_manifest']
    binding, boundary = admitted['binding'], admitted['boundary']
    schedule = tuple(int(step) for step in schedule)
    if updates != UPDATES_5000 or schedule != gate.schedule:
        raise ValueError('The 5000 worker requires the contract update budget/schedule')
    attempt_id = attempt_id or ('resume_' if resume else 'fresh_') + str(time.time_ns())
    os.environ.update(OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', HF_HUB_OFFLINE='1',
                      TRANSFORMERS_OFFLINE='1')
    os.environ.setdefault('MUJOCO_GL', 'osmesa')
    os.environ.setdefault('PYOPENGL_PLATFORM', 'osmesa')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    from research.pi0_min_train_20261021.science_next.adapter import Server
    from research.pi0_min_train_20261021.science_next.durable import write
    from research.pi0_min_train_20261021.science_train_v1.backend import Pi0Backend
    from research.pi0_min_train_20261021.science_train_v1.caller import admitted_data
    from research.pi0_min_train_20261021.science_train_v1.state import Provider
    from research.pi0_min_train_20261021.science_phase_v1.proofs import Proofs, writer
    from research.pi0_min_train_20261021.platform_v1.phase import terminal
    from research.pi0_modelscope_formal_20261030.adapter_r2 import prepare_base
    from research.pi0_modelscope_formal_20261030.storage_r2 import ModelScopeStorage

    runroot = root / 'science_run'
    runroot.mkdir(exist_ok=True)
    with writer(runroot, identity):
        opened_path = runroot / 'OPENED.json'
        if opened_path.is_file():
            if not resume:
                raise FileExistsError('Opened 5000 run; use --resume')
            opened = read_json(opened_path)
            if opened.get('identity') != identity or opened.get('updates') != updates or \
                    tuple(opened.get('schedule', [])) != schedule:
                raise ValueError('Opened run identity/update budget/schedule differs')
        else:
            if resume:
                raise FileNotFoundError('Resume requires an opened run')
            write_json_replace(opened_path, dict(
                identity=identity, provider='modelscope_nas', session_id=binding['session_id'],
                execution_grant_sha256=binding['execution_grant']['sha256'],
                updates=updates, schedule=list(schedule), epoch=time.time(),
                attempt=attempt_id))
        data_root = (root / binding['data_root']).resolve()
        data_root.relative_to(root)
        data = admitted_data(data_root, binding['data_manifest_sha256'])
        if digest(data.stats) != binding['stats_sha256']:
            raise ValueError('Actual common96 statistics differ')
        storage = ModelScopeStorage(root)
        provider = Provider(storage)
        proofs = Proofs(runroot, identity, provider)
        base = {}
        world = None
        ledger = None
        phase = 'PROBE'
        try:
            if not resume:
                probe = runroot / 'PROBE.json'
                write_json_replace(probe, dict(identity=identity, epoch=time.time(),
                                               session_id=binding['session_id']))
                proofs.publish(probe, 'storage_probe')
                phase = 'QUALIFICATION'
                boundary.before_phase()
                caps = evaluation_caps(gate, schedule)

                def factory():
                    base.update(prepare_base(root, data, admitted['qualification']))
                    write(runroot / 'qualification' / 'STRICT_LOADING.json', base['loading'])
                    return Server(base['model'], data.stats, base['processor'].tokenizer, 'cuda')

                world, server, ledger = _integrated_qualification_5000(
                    root, runroot / 'qualification',
                    read_json(root / 'OBSERVATION_CONTRACT.json'),
                    read_json(root / 'BACKEND_BINDING.json'), identity,
                    boundary.deadline(), factory, caps)
                boundary.follow_credentials(ledger)
                actual = read_json(runroot / 'qualification' / 'RESULT.json')
                if actual.get('status') != 'AMD_5000_QUALIFICATION_COMPLETE_NOT_SCIENCE':
                    raise ValueError('Actual AMD native qualification not complete')
                qual = runroot / 'qualification'
                proofs.seal('qualification', [path for path in qual.rglob('*')
                                             if path.is_file() and path.name != 'EVALUATION_LEDGER.json'],
                            dict(status=actual['status'], caps=caps))
            else:
                proofs.load_phase('qualification')
                base.update(prepare_base(root, data, admitted['qualification']))
                resume_logs = runroot / 'RESUME_LOGS'
                resume_logs.mkdir(exist_ok=True)
                write_json_replace(resume_logs / ('STRICT_LOADING_' + attempt_id + '.json'),
                                   base['loading'])
                world, server, ledger = _open_resume_world(root, runroot, binding, base, data,
                                                           boundary, schedule, gate, attempt_id)
            checkpoints = CheckpointsV2(runroot / 'checkpoints', identity, REAL, provider,
                                        CosineScheduler.from_gate(gate),
                                        minimum_free_bytes=gate.disk_minimum_free_bytes)
            errors = ErrorCounter()
            saved = None
            resume_payload = None
            if resume:
                recovery = checkpoints.recover_incomplete()
                claims = runroot / 'RESUME_CLAIMS'
                claims.mkdir(exist_ok=True)
                write_json_replace(claims / ('RECOVERY_' + attempt_id + '.json'), dict(
                    attempt=attempt_id, epoch=time.time(), **recovery))
                if resume_receipt:
                    saved = checkpoints.load(resume_receipt)
                    receipt, _ = checkpoints.check(resume_receipt)
                else:
                    latest = checkpoints.latest()
                    if latest is None:
                        raise FileNotFoundError('No committed checkpoint to resume from')
                    saved, receipt = latest['payload'], latest['receipt']
                resume_payload = dict(saved, _receipt_path=receipt['receipt_path'])
                backend = Pi0Backend(base['model'], base['processor'], identity, base['loading'])
                write_json_replace(claims / ('RESUME_' + attempt_id + '.json'), dict(
                    attempt=attempt_id, step=saved['step'], identity=identity,
                    config_sha256=identity['config_sha256'],
                    source_manifest_sha256=identity['source_manifest_sha256'],
                    checkpoint_receipt=str(receipt.get('receipt_path')),
                    checkpoint_sha256=receipt.get('sha256'),
                    no_compute_replay_of_committed_updates=True, epoch=time.time()))
                write_json_replace(runroot / 'RESUME_CLAIMS' / ('PERMIT_' + attempt_id + '.json'),
                                   dict(status='RECOVERED_LATEST_COMMITTED',
                                        checkpoint_step=saved['step'],
                                        checkpoint_sha256=receipt.get('sha256'),
                                        owner_exited_proven_by_writer_lock=True,
                                        epoch=time.time()))
            else:
                backend = Pi0Backend(base['model'], base['processor'], identity, base['loading'])
            paired_fingerprints = {}
            if resume and (runroot / eval_name(0) / 'COMMITTED.json').is_file():
                base_eval = proofs.load_phase(eval_name(0))
                for row in base_eval.get('rows', []):
                    if row.get('initial_fingerprint') is not None:
                        paired_fingerprints[str(row.get('root')) + '_' +
                                            str(row.get('condition'))] = \
                            row['initial_fingerprint']

            def evaluate_step(step, receipt_path):
                from research.pi0_min_train_20261021.worker import restore_rng, rng
                name = eval_name(step)
                if (runroot / name / 'COMMITTED.json').is_file():
                    proofs.load_phase(name)
                    return
                if (runroot / name).exists():
                    write_json_replace(runroot / name / 'INCOMPLETE.json',
                                       dict(status='INCOMPLETE_RETAINED', step=step,
                                            epoch=time.time(),
                                            note='opened evaluation is never recomputed'))
                    errors.add('EVALUATION_INCOMPLETE_ON_RESUME', name, update=step)
                    return
                receipt = _receipt_meta(receipt_path, identity)
                saved_rng = rng()
                try:
                    result = evaluate(proofs, step, name, world, server, identity, gate,
                                      boundary, paired_fingerprints or None,
                                      receipt['sha256'], errors)
                finally:
                    restore_rng(saved_rng)
                if step == 0:
                    for row in result.get('rows', []):
                        if row.get('initial_fingerprint') is not None:
                            paired_fingerprints[str(row.get('root')) + '_' +
                                                str(row.get('condition'))] = \
                                row['initial_fingerprint']
                if result.get('n') != 12:
                    errors.add('EVALUATION_DENOMINATOR_INCOMPLETE', name, update=step,
                               detail='expected 12 episodes, retained ' + str(result.get('n')))

            boundary.before_phase()
            phase = 'TRAIN5000'
            value = train(runroot / 'training', backend, data, checkpoints, updates=updates,
                          schedule=schedule, identity=identity,
                          source_manifest=source_manifest,
                          stop_requested=boundary.stop_requested, resume=resume_payload,
                          on_step=evaluate_step, attempt=dict(id=attempt_id),
                          errors=errors)
            engine = check_engine(root, source_manifest_path=gate.source_manifest_path)
            if engine['status'] != 'UNCHANGED':
                raise RuntimeError('Training-kernel bytes changed during the run')
            indexes = write_all(runroot, schedule, gate=gate, identity=identity,
                                source_manifest=source_manifest, engine=engine)
            value = dict(value, indexes=indexes, engine_status=engine['status'])
            if value['status'] == 'TRAINING5000_DURABLE':
                training_files = [runroot / 'training' / 'RESULT.json',
                                  runroot / 'training' / 'CALLS.jsonl',
                                  runroot / 'training' / 'METRICS.jsonl',
                                  runroot / 'TRAINING_LEDGER.json',
                                  runroot / 'CHECKPOINT_INDEX.json',
                                  runroot / 'FINAL_RESULT.md']
                training_commit = runroot / 'training' / 'COMMITTED.json'
                if training_commit.is_file():
                    proofs.load_phase('training')
                else:
                    proofs.seal('training', [path for path in training_files if path.is_file()],
                                value)
                terminal_path = runroot / 'TERMINAL.json'
                if terminal_path.is_file():
                    existing = read_json(terminal_path)
                    if existing.get('identity') != identity:
                        raise ValueError('Existing TERMINAL identity differs')
                    provider_path = runroot / 'TERMINAL_PROVIDER.json'
                    if provider_path.is_file():
                        proofs.validate_files([read_json(provider_path)])
                    return dict(existing, terminal_provider_commit=True,
                                resumed_existing_terminal=True)
                index = read_json(runroot / 'CHECKPOINT_INDEX.json')
                episodes = sum(row.get('denominator', 0) for row in index['evaluations'])
                return terminal(proofs, dict(
                    status='SCIENCE_PHASES_DURABLE_PENDING_FINAL_HOST_CLOSEOUT',
                    identity=identity, formal_optimizer_updates=5000,
                    registered_scientific_episodes=episodes,
                    evaluations=[row['step'] for row in index['evaluations']],
                    checkpoint_selection='FINAL_5000_ONLY',
                    runtime_release='ROOT_EXACT_MODELSCOPE_CLOSEOUT_REQUIRED'))
            return value
        except BaseException as error:
            write_json_replace(runroot / 'FAILED.json', dict(
                status='STOPPED_PRESERVE_PHASE_NO_REPLAY', phase=phase, identity=identity,
                error_type=type(error).__name__, updates=updates, schedule=list(schedule),
                cross_vm_compute_resume='NOT_QUALIFIED', epoch=time.time()))
            try:
                write_all(runroot, schedule, gate=gate, identity=identity,
                          source_manifest=source_manifest,
                          engine=check_engine(root, source_manifest_path=gate.source_manifest_path))
            except BaseException:
                pass
            raise
        finally:
            if world is not None:
                try:
                    world.close()
                except BaseException:
                    pass
