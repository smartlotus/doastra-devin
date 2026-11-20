"""Authorized-only frozen-teacher execution; checkpoint after every H6 block."""
import copy
import hashlib
from pathlib import Path
import numpy as np
from research.skill_recovery import common
from research.teacher_state_effect import branch
from research.rotation_reference.runner import arrays_digest, query_data, seed_for
from research.control_induced_transfer import native_entry
from research.p1_closeout.runtime import progress
from . import config
from .runtime import Ledger, Paused, Exhausted, teacher_query, checkpoint, load_checkpoint

TRACE = ('block_xy', 'target_xy', 'ee_xy', 'joint_state', 'dxy', 'yaw_error_deg', 'signed_yaw_error_deg')


def reached(state):
    return bool(state['dxy'] <= .015 and state['yaw_error_deg'] <= 5.)


def validate_continuation(run, c, case, row, a):
    cut = case['cut_step']
    count = row['controls']
    if (row['case_key'] != case['key'] or row['contract_digest'] != c['digest']
        or row['start_step'] != cut or not 1 <= count <= 1000 - cut
        or row['last_step'] != cut + count):
        raise ValueError('continuation identity/horizon mismatch')
    for n in TRACE:
        if a[n].shape[0] != count + 1 or not np.isfinite(a[n]).all():
            raise ValueError('incomplete/nonfinite physical trace: ' + n)
    if (a['integration'].shape[0] != count + 1 or not np.isfinite(a['integration']).all()
        or a['action_xy'].shape != (count, 2) or a['action_xy'].dtype != np.float32
        or not np.isfinite(a['action_xy']).all()
        or not np.array_equal(a['mocap_xy'].astype(np.float32), a['action_xy'])):
        raise ValueError('invalid action/native accounting')
    old = common.episode_unit(common.ROOT / c['source_run'], 'cuts', case['key'])
    packet = native_entry.from_arrays(old[1])
    if not np.array_equal(a['integration'][0], packet['integration']):
        raise ValueError('teacher continuation did not begin at the actual saved native entry')
    hits = np.flatnonzero((a['dxy'] <= .015) & (a['yaw_error_deg'] <= 5.))
    if hits.tolist() != ([count] if row['success'] else []):
        raise ValueError('first simultaneous success changed')
    if row['first_success_absolute_step'] != (cut + count if row['success'] else None):
        raise ValueError('first success receipt changed')
    if not row['success'] and row['last_step'] != 1000:
        raise ValueError('partial technical trial cannot become a scientific failure')
    offset = 0
    for entry in row['query_executions']:
        lanes, step, key = entry['lanes'], entry['step'], entry['key']
        if step != cut + offset or key != case['key'] + '|' + str(step) or not 1 <= lanes <= 6:
            raise ValueError('teacher executed-lane sequence changed')
        saved = common.episode_unit(run, 'queries', key)
        if saved is None: raise ValueError('teacher query receipt missing')
        q, z = saved
        expected_seed = seed_for(c, dict(seed=int(case['key'].split('|')[-1]), cut_step=cut), step)
        if (q['contract_digest'] != c['digest'] or q['case_key'] != case['key'] or q['step'] != step
            or q['seed'] != expected_seed or q['nfe'] != 100
            or q['input_sha256'] != arrays_digest({n: z[n] for n in ('cam_top', 'cam_side', 'joint_state')})
            or q['native_sha256'] != arrays_digest({'integration': z['pre_integration']})
            or not np.array_equal(z['pre_integration'], a['integration'][offset])
            or z['teacher_raw_chunk'].shape != (16, 2) or z['teacher_raw_chunk'].dtype != np.float32
            or not np.isfinite(z['teacher_raw_chunk']).all()
            or not np.array_equal(z['teacher_raw_chunk'][1:1+lanes], a['action_xy'][offset:offset+lanes])):
            raise ValueError('raw teacher/sampling/action provenance mismatch')
        if offset == 0 and q['input_sha256'] != packet['input_sha256']:
            raise ValueError('first teacher input differs from genuine saved two-frame entry')
        if lanes < 6 and offset + lanes != count:
            raise ValueError('partial nonterminal H6 execution')
        offset += lanes
    if offset != count: raise ValueError('missing or duplicated executed controls')


def continue_case(run, c, case, backend, ledger, get_teacher):
    unit = load_checkpoint(run, c, case)
    if unit is None:
        _, data = common.episode_unit(common.ROOT / c['source_run'], 'cuts', case['key'])
        packet = native_entry.from_arrays(data)
        revision, executions, trace = 0, [], None
    else:
        receipt, packet, trace = unit
        revision, executions = receipt['revision'], receipt['query_executions']
        count = packet['current_step'] - case['cut_step']
        if (len(trace['action_xy']) != count or len(trace['integration']) != count + 1
            or sum(q['lanes'] for q in executions) != count):
            raise ValueError('checkpoint accumulated trajectory/cursor mismatch')
    ledger.boundary()
    window = native_entry.restore(backend, packet, lambda: ledger.reserve('restores'))
    env = backend.env
    initial = branch.truth(backend, window[-1])
    if reached(initial): raise ValueError('nonterminal entry already succeeds')
    if trace is None:
        trace = {n: [np.asarray(initial[n]).copy()] for n in TRACE}
        trace.update(integration=[branch.integration(backend)], action_xy=[], mocap_xy=[])
        checkpoint(run, c, case, revision, packet, trace, executions)
    else:
        if not np.array_equal(trace['integration'][-1], branch.integration(backend)):
            raise ValueError('checkpoint final state differs from restored continuation')
        trace = {n: list(v) for n, v in trace.items()}
    while env.current_step < 1000:
        ledger.boundary()
        step = int(env.current_step)
        if ledger.state['caps']['controls'] - ledger.state['controls'] < min(6, 1000-step):
            raise Exhausted('remaining charged control allowance cannot complete the next H6 block')
        progress(run, 'frozen DDPM100 continuation', case_key=case['key'], episode_step=step,
                 teacher_queries=ledger.state['queries'], controls=ledger.state['controls'])
        key, chunk = teacher_query(run, c, case, backend, window, ledger, get_teacher)
        ledger.begin_chunk(key)
        lanes = 0
        for action in chunk[:min(6, 1000-step)]:
            # Once admitted, finish at most six controls before acknowledging
            # STOP/time; every attempted action remains inside the work cap.
            ledger.reserve('controls')
            obs, _, terminated, truncated, _ = env.step(action)
            state = branch.truth(backend, obs)
            success = reached(state)
            if bool(terminated) != success: raise ValueError('task success predicate changed')
            actual = env.data.mocap_pos[env.mocap_id, :2].copy()
            if not np.array_equal(actual.astype(np.float32), action):
                raise ValueError('absolute physical teacher target execution changed')
            if truncated and not success and env.current_step != 1000:
                raise ValueError('early truncation is technical incomplete, not failure')
            for n in TRACE: trace[n].append(np.asarray(state[n]).copy())
            trace['integration'].append(branch.integration(backend))
            trace['action_xy'].append(action.copy())
            trace['mocap_xy'].append(actual)
            window = [window[-1], copy.deepcopy(obs)]
            lanes += 1
            if success or truncated: break
        executions.append(dict(key=key, step=step, lanes=lanes))
        if success or env.current_step == 1000:
            row = dict(case_key=case['key'], contract_digest=c['digest'], start_step=case['cut_step'],
                last_step=int(env.current_step), controls=len(trace['action_xy']), success=success,
                query_executions=executions, first_success_absolute_step=int(env.current_step) if success else None,
                scope=c['scope'])
            a = {n: np.asarray(v) for n, v in trace.items()}
            a['action_xy'] = a['action_xy'].astype(np.float32)
            validate_continuation(run, c, case, row, a)
            common.episode_unit(run, 'continuations', case['key'], row=row, arrays=a)
            ledger.save()
            return row
        packet = native_entry.capture(backend, window, pending_actions=[])
        revision += 1
        checkpoint(run, c, case, revision, packet, trace, executions)
        ledger.boundary()


def saved_audit(run, c, ledger):
    rows, controls, query_keys = [], 0, set()
    for case in c['cases']:
        saved = common.episode_unit(run, 'continuations', case['key'])
        if saved is None: raise ValueError('missing complete teacher case')
        row, a = saved
        validate_continuation(run, c, case, row, a)
        rows.append(row)
        controls += row['controls']
        query_keys.update(q['key'] for q in row['query_executions'])
    query_receipts = list((Path(run) / 'units/queries').glob('*.json'))
    if len(query_receipts) != ledger.state['queries'] or len(query_keys) != len(query_receipts):
        raise ValueError('teacher query budget/commit/use mismatch')
    attempts = [common.read_json(p)['row']['attempt'] for p in query_receipts]
    if sorted(attempts) != list(range(1, len(attempts)+1)):
        raise ValueError('missing or duplicated teacher sampling attempt')
    if (sum(ledger.state['control_attempts'].values()) != ledger.state['controls']
        or ledger.state['controls'] < controls or any(n > 6 for n in ledger.state['control_attempts'].values())
        or ledger.state['pending_query'] is not None
        or any(ledger.state[n] > cap for n, cap in c['caps'].items())):
        raise ValueError('actual attempted work ledger does not reconcile')
    return dict(status='PASS_SAVED_TWO_STATE_TEACHER_AUDIT', rows=rows,
        completed_trajectory_controls=controls, charged_control_attempts=ledger.state['controls'],
        teacher_queries=len(query_keys), no_training=True, no_reset_calls=True,
        limit='Saved provenance audit, not independent peer review or method confirmation.')


def execute(c, resume=False):
    config.validate(c, authorized=True)
    run = config.RUN
    if common.owner_alive(run): raise ValueError('existing live worker retained')
    manifest = dict(task='control-transfer-teacher', contract_digest=c['digest'])
    if resume:
        if common.read_json(run / 'MANIFEST.json') != manifest: raise ValueError('exact run required')
    else:
        run.mkdir(parents=True, exist_ok=True)
        with (run / 'MANIFEST.json').open('x', encoding='utf-8') as f:
            import json
            json.dump(manifest, f)
    if (run / 'RESULT.json').exists(): raise ValueError('completed experiment is closed')
    backend = teacher = ledger = None
    try:
        with common.worker_session(run, stage='two-state teacher reachability', device='cuda:0'):
            ledger = Ledger(run, c)
            try:
                ledger.boundary()
                ledger.reconcile_query()
                common.write_json(run / 'PIPELINE_STATE.json', dict(status='RUNNING', contract_digest=c['digest'], current_stage='two fixed teacher cases'))
                from spatial.backend import RealBackend
                from research.shared_cut.gpu import require_discrete
                from research.perception_lifecycle.probe import bound_release
                def gpu(role, b):
                    identity = require_discrete(b)
                    path = run / 'GPU_IDENTITIES.json'
                    old = common.read_json(path) if path.exists() else []
                    common.write_json(path, old + [dict(role=role, utc=common.now_utc(), **identity)])
                def get_teacher():
                    nonlocal teacher
                    if teacher is None:
                        ledger.boundary()
                        ledger.reserve('backend_initializations')
                        from research.deployment_efficiency.g05_teacher_cache import TeacherChunkServer
                        from research.skill_recovery.teacher_feature_bridge import load_protocol
                        teacher = TeacherChunkServer(load_protocol(), device='cuda:0')
                        teacher.load()
                        if any(p.device.type != 'cuda' or p.device.index != 0 or p.requires_grad for p in teacher.policy.parameters()):
                            raise ValueError('teacher must remain frozen on CUDA:0')
                        gpu('teacher', teacher.backend)
                    return teacher
                rows = []
                for case in c['cases']:
                    saved = common.episode_unit(run, 'continuations', case['key'])
                    if saved is not None:
                        validate_continuation(run, c, case, *saved)
                        rows.append(saved[0])
                        continue
                    if backend is None:
                        ledger.boundary()
                        ledger.reserve('backend_initializations')
                        backend = RealBackend('cuda:0')
                        gpu('environment', backend)
                    rows.append(continue_case(run, c, case, backend, ledger, get_teacher))
                    progress(run, 'committed teacher case', episodes_done=len(rows), episodes_planned=2)
                config.validate(c, authorized=True)
                ledger.save()
                audit = saved_audit(run, c, ledger)
                common.write_json(run / 'RAW_AUDIT.json', audit)
                n = sum(r['success'] for r in rows)
                reading = ('both_fixed_teacher_cases_recoverable' if n == 2 else
                           'neither_fixed_teacher_case_recovered' if n == 0 else 'mixed_fixed_teacher_recoverability')
                common.write_json(run / 'RESULT.json', dict(status='COMPLETE', contract_digest=c['digest'], rows=rows,
                    reading=reading, budget=ledger.state, scope=c['scope'], student_learning_established=False,
                    independent_confirmation=False, novelty_established=False))
                common.write_json(run / 'PIPELINE_STATE.json', dict(status='COMPLETE', contract_digest=c['digest'], current_stage=reading, cases_complete=2))
            except (Paused, Exhausted) as exc:
                common.write_json(run / ('PAUSE_REQUEST.json' if isinstance(exc, Paused) else 'BUDGET_EXHAUSTED.json'), dict(reason=str(exc)))
                common.write_json(run / 'PIPELINE_STATE.json', dict(status='PAUSED' if isinstance(exc, Paused) else 'BUDGET_EXHAUSTED', contract_digest=c['digest'], reason=str(exc)))
            finally:
                # Cleanup remains charged and does not replace committed results.
                try:
                    from research.perception_lifecycle.probe import bound_release
                    if teacher is not None and teacher.backend is not None:
                        bound_release(teacher.backend)
                        teacher.backend = None
                    if backend is not None: bound_release(backend)
                finally:
                    ledger.close()
    except BaseException as exc:
        if not (run / 'RESULT.json').exists() and not common.owner_alive(run):
            common.write_json(run / 'PIPELINE_STATE.json', dict(status='FAILED_TECHNICAL', contract_digest=c['digest'], error=str(exc)))
        raise
