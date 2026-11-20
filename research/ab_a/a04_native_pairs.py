"""Collect A04 paired labels from a frozen native runtime, via injected dependencies.

Spec has run_id/binding/scene/deadline_monotonic/active_seconds/evidence_cap_bytes,
the A03 action bounds, MatrixBudget limits plus capture_controls/branch_controls,
source_hashes keyed by head, ordered roots, and ordered CutSlot dictionaries.
Roots bind root_id/reset_seed/condition/target_offset_xy_m/head/policy_seed.
The caller owns runtime qualification, immutable launch and cloud archiving.
"""
from __future__ import annotations

from dataclasses import asdict
import math
import re
import time

import numpy as np

from .a03_baseline_qualification import ambient, envelope, numeric_truth
from .a03_mechanism_matrix import Boundary, Journal, MatrixBudget, physical_reset_sha
from .a04_pair_data import (BranchOutcome, CutIdentity, CutSlot, FEATURE_FIELDS, FEATURE_SCHEMA,
                            PAIR_SCHEMA, aligned_features, paired_label)
from .interface import AdoptionAction, PlanSpec
from .native_interface import array_sha, commit, identity, restore_ambient, sha, window


NATIVE_HORIZON = 1000
CHUNK = 6


class PairBudget(MatrixBudget):
    def __init__(self, evidence, spec, resume=False):
        super().__init__(evidence, spec, resume)
        if resume:
            parts = ('capture_controls', 'branch_controls')
            if (any(type(self.counts.get(key)) is not int or not 0 <= self.counts[key] <= spec['limits'][key]
                    for key in parts) or sum(self.counts[key] for key in parts) != self.counts['controls']):
                raise ValueError('Existing A04 capture/branch charges do not reconcile')
        else:
            self.counts.update(capture_controls=0, branch_controls=0)
            commit(self.path, self.value)


def validate_spec(spec):
    roots = spec['roots']
    slots = tuple(CutSlot(**value) for value in spec['slots'])
    root_ids = [root['root_id'] for root in roots]
    if not 0 < len(roots) <= 16 or len(set(root_ids)) != len(roots) or len({root['reset_seed'] for root in roots}) != len(roots):
        raise ValueError('A04 requires unique frozen training roots and reset seeds')
    if len(slots) != 2*len(roots) or len({slot.cut_id for slot in slots}) != len(slots):
        raise ValueError('A04 requires two unique planned cut slots per root')
    if any(a.order >= b.order for a, b in zip(slots, slots[1:])):
        raise ValueError('A04 cut slots must retain their frozen order')
    offsets = {'home': (0., 0.), 'target_x_m020': (-.02, 0.), 'target_x_p020': (.02, 0.),
               'target_y_m020': (0., -.02), 'target_y_p020': (0., .02)}
    sources = {int(key): value for key, value in spec['source_hashes'].items()}
    for root in roots:
        if (not re.fullmatch(r'[A-Za-z0-9_-]+', root['root_id'])
                or root['condition'] not in offsets or tuple(root['target_offset_xy_m']) != offsets[root['condition']]
                or type(root['policy_seed']) is not int or root['policy_seed'] < 0
                or type(root['reset_seed']) is not int or root['head'] not in sources
                or not re.fullmatch(r'[a-f0-9]{64}', sources[root['head']])):
            raise ValueError('A04 train root target, source or seed identity differs')
        pair = [slot for slot in slots if slot.root_id == root['root_id']]
        if (len(pair) != 2 or pair[0].control >= pair[1].control
                or any(slot.control % CHUNK == 0 or slot.head != root['head']
                       or slot.source_id != f"fte{root['head']}"
                       or not re.fullmatch(r'[A-Za-z0-9_-]+', slot.cut_id) for slot in pair)):
            raise ValueError('A04 requires two chronological within-block cuts on the frozen head')
    limits = spec['limits']
    for key, cap in (('capture_controls', 16000), ('branch_controls', 64000), ('controls', 80000),
                     ('physics_steps', 4000000), ('restores', 64), ('resets', 16)):
        if type(limits[key]) is not int or not 0 <= limits[key] <= cap:
            raise ValueError(f'A04 budget outside contract: {key}')
    update_limit = limits.get('optimizer_updates', limits.get('updates'))
    if (limits['initial_controls'] != 0 or type(update_limit) is not int or not 0 <= update_limit <= 2000
            or not 0 < spec['active_seconds'] <= 14400 or not math.isfinite(spec['deadline_monotonic'])
            or spec['action_bounds_m'] != [[.075, -.17], [.39, .17]]):
        raise ValueError('A04 run limits differ from the original native contract')
    return roots, slots, sources


def restore_rng(value):
    restore_ambient(value)
    if 'cuda0' in value:
        import torch

        torch.cuda.set_rng_state(torch.from_numpy(np.frombuffer(bytes.fromhex(value['cuda0']), dtype=np.uint8).copy()), 0)
    if identity(ambient()) != identity(value):
        raise ValueError('A04 restored CPU or CUDA RNG differs')


def query(policy, current, source_id, rng, budget, label, prepare_history, journal):
    control = current.current.control
    budget.reserve(f'{label}:query:{control}', active_queries=1)
    frames, raw_hash = prepare_history(current.previous.model_observation(), current.current.model_observation(),
                                       previous_step=max(0, control-1), current_step=control)
    rng_before = identity(ambient())
    query_nonce = int(rng.integers(0, 2**63-1))
    feature, actions = policy.chunk(frames, return_feature=True)
    feature, actions = np.asarray(feature), np.asarray(actions)
    if (feature.shape != (266,) or not np.isfinite(feature).all()
            or actions.shape != (CHUNK, 2) or actions.dtype != np.float32 or not np.isfinite(actions).all()
            or identity(ambient()) != rng_before):
        raise ValueError('A04 deterministic native FTE query differs')
    plan = PlanSpec(f'{label}:{control}', control, control, tuple(map(tuple, actions.astype(float))), source_id)
    journal.write(dict(kind='query', plan=asdict(plan), nonce=query_nonce, feature_sha256=array_sha(feature),
                       raw_model_input_sha256=raw_hash, observation_sha256=current.observation_sha256))
    budget.completed()
    return plan


def step(env, mj, codec, current, plan, phase, budget, label, success, journal):
    control = current.current.control
    action = np.asarray(plan.action_at(control), dtype=np.float32)
    try:
        envelope(action, budget.spec['action_bounds_m'])
    except ValueError:
        journal.write(dict(kind='invalid_action', control=control, plan_id=plan.plan_id,
                           lane=plan.lane_at(control), action=action.tolist()))
        return current, action, 'SELECTED_ACTION_OUTSIDE_ENVELOPE'
    before = numeric_truth(env)
    budget.reserve(f'{label}:native:{control}', controls=1, physics_steps=50, renders=1, **{phase: 1})
    obs, _, term, trunc, _ = env.step(action)
    if (env.current_step != control+1 or not math.isclose(env.data.time-before['time'], .1, abs_tol=1e-10, rel_tol=0)
            or not np.array_equal(env.data.mocap_pos[env.mocap_id, :2].astype(np.float32), action)
            or bool(term) != bool(success(env)) or (trunc and env.current_step != NATIVE_HORIZON)):
        raise ValueError('A04 original native step or success predicate differs')
    next_window = window([current.current.model_observation(), obs], control+1)
    journal.write(dict(kind='control', control=control, plan_id=plan.plan_id, lane=plan.lane_at(control),
        action=action.tolist(), terminated=bool(term), truncated=bool(trunc),
        truth_before=before, truth_after=numeric_truth(env),
        observation_sha256=next_window.observation_sha256, integration_sha256=array_sha(codec.integration(env, mj))))
    budget.completed()
    terminal = 'ORIGINAL_NATIVE_FULL_SUCCESS' if term else ('NATIVE_HORIZON' if env.current_step == NATIVE_HORIZON else None)
    return next_window, action, terminal


def save_cut(evidence, budget, env, mj, codec, current, previous, old, new, rng, slot, source_sha):
    features = aligned_features(current, previous_action_xy=previous, old=old, new=new)
    pending = np.asarray(old.actions[old.lane_at(slot.control):], dtype=np.float32)
    queue = dict(old=asdict(old), new=asdict(new), pending_old_xy=pending.tolist())
    rngs = dict(ambient=ambient(), policy=rng.bit_generator.state)
    path = evidence / f'CUT_{slot.cut_id}.npz'
    budget.reserve(f'{slot.cut_id}:save_cut')
    packet = codec.capture(env, mj, [current.previous.model_observation(), current.current.model_observation()],
                           pending, binding=budget.spec['binding'], query_rng=rngs, counters=budget.counts.copy())
    used = sum(p.stat().st_size for p in evidence.rglob('*') if p.is_file())
    digest = codec.save(path, packet, max_bytes=budget.spec['evidence_cap_bytes']-used-1024**2)
    cut = CutIdentity(slot, digest, identity(queue), identity(rngs), source_sha)
    meta = dict(cut_identity=asdict(cut), queue=queue, rng=rngs, features=features,
                observation_sha256=current.observation_sha256, integration_sha256=array_sha(codec.integration(env, mj)))
    commit(path.with_suffix('.json'), meta)
    budget.completed()
    return cut, meta, path


def capture_root(spec, evidence, budget, env, mj, codec, root, slots, policy, source_sha,
                 prepare_history, success, saved, missing):
    label = f"capture_{root['root_id']}"
    journal = Journal(evidence / f'{label}.jsonl.gz')
    target_slots = {slot.control: slot for slot in slots}
    current_slot = None
    try:
        budget.reserve(f'{label}:reset', resets=1, renders=1)
        offset = np.asarray(root['target_offset_xy_m'])
        env.target_xy = None if root['condition'] == 'home' else env.sign_home_xy + offset
        obs, _ = env.reset(seed=root['reset_seed'])
        if (env.current_step != 0 or env.max_steps != NATIVE_HORIZON or env.model.opt.timestep != .002
                or not np.array_equal(env.model.body_pos[env.sign_body, :2], env.sign_home_xy + offset)):
            raise ValueError('A04 native training root identity differs')
        current = window([obs, obs], 0)
        initial_success = bool(success(env))
        journal.write(dict(kind='initial', root=root, physical_root_sha256=physical_reset_sha(env),
                           observation_sha256=current.observation_sha256, initial_success=initial_success))
        budget.completed()
        if initial_success:
            missing.update({slot.cut_id: 'INVALID_INITIAL' for slot in slots})
            return
        rng = np.random.default_rng(root['policy_seed'])
        active, previous = None, None
        source_id = slots[0].source_id
        for control in range(slots[-1].control+1):
            budget.guard()
            current_slot = target_slots.get(control)
            if control % CHUNK == 0:
                active = query(policy, current, source_id, rng, budget, label, prepare_history, journal)
            if current_slot is not None:
                proposed = query(policy, current, source_id, rng, budget, f'{current_slot.cut_id}:shared',
                                 prepare_history, journal)
                saved[current_slot.cut_id] = save_cut(evidence, budget, env, mj, codec, current, previous,
                    active, proposed, rng, current_slot, source_sha)
                if control == slots[-1].control:
                    return
                current_slot = None
            current, previous, terminal = step(env, mj, codec, current, active, 'capture_controls', budget, label, success, journal)
            if terminal:
                missing.update({slot.cut_id: 'CAPTURE_'+terminal for slot in slots if slot.cut_id not in saved})
                return
    except Exception as error:
        reason = f'{type(error).__name__}: {error}'[:1000]
        for slot in slots:
            if slot.cut_id not in saved:
                missing[slot.cut_id] = 'TECHNICAL_UNKNOWN' if slot == current_slot else 'CAPTURE_INTERRUPTED'
        journal.write(dict(kind='technical_unknown', reason=reason, pending=budget.value['pending']))
        raise
    finally:
        journal.close()


def restore_cut_state(spec, budget, env, mj, codec, saved_cut, label):
    cut, meta, path = saved_cut
    budget.reserve(f'{label}:restore', restores=1, renders=1)
    history, pending, native = codec.restore(env, mj, codec.load(path, cut.native_sha256), binding=spec['binding'])
    current = window(history, cut.slot.control)
    if (env.current_step != cut.slot.control or current.observation_sha256 != meta['observation_sha256']
            or array_sha(codec.integration(env, mj)) != meta['integration_sha256']
            or identity(meta['queue']) != cut.queue_sha256 or identity(meta['rng']) != cut.rng_sha256
            or identity(native['query_rng']) != cut.rng_sha256
            or not np.array_equal(pending, np.asarray(meta['queue']['pending_old_xy'], dtype=np.float32))):
        raise ValueError('A04 exact native restore, queue, history or RNG differs')
    restore_rng(meta['rng']['ambient'])
    rng = np.random.default_rng()
    rng.bit_generator.state = meta['rng']['policy']
    budget.completed()
    return current, rng


def run_branch(spec, evidence, budget, env, mj, codec, saved_cut, action, policy, prepare_history, success):
    cut, meta, path = saved_cut
    label = f'{cut.slot.cut_id}_{action.value}'
    trace = evidence / f'BRANCH_{label}.jsonl.gz'
    journal = Journal(trace)
    controls, status, reason = 0, 'TECHNICAL_UNKNOWN', None
    try:
        current, rng = restore_cut_state(spec, budget, env, mj, codec, saved_cut, label)
        plan = PlanSpec(**meta['queue']['old' if action is AdoptionAction.CONTINUE else 'new'])
        journal.write(dict(kind='restore', cut_identity=asdict(cut), intervention=action.value))
        for control in range(cut.slot.control, NATIVE_HORIZON):
            budget.guard()
            if control > cut.slot.control and (control-cut.slot.control-1) % CHUNK == 0:
                plan = query(policy, current, cut.slot.source_id, rng, budget, label, prepare_history, journal)
            current, _, terminal = step(env, mj, codec, current, plan, 'branch_controls', budget, label, success, journal)
            controls = current.current.control-cut.slot.control
            if terminal:
                reason = terminal
                status = 'SUCCESS' if terminal == 'ORIGINAL_NATIVE_FULL_SUCCESS' else 'VALID_POLICY_FAILURE'
                break
    except Exception as error:
        reason = f'{type(error).__name__}: {error}'[:1000]
        journal.write(dict(kind='technical_unknown', reason=reason, pending=budget.value['pending']))
    finally:
        journal.write(dict(kind='terminal', status=status, reason=reason, completed_controls=controls))
        journal.close()
    outcome = BranchOutcome(cut, action, status, status != 'TECHNICAL_UNKNOWN',
                            status == 'SUCCESS' if status != 'TECHNICAL_UNKNOWN' else None, reason)
    return outcome, dict(status=status, committed=outcome.committed, full_success=outcome.full_success,
                         reason=reason, completed_controls=controls, evidence=trace.name, evidence_sha256=sha(trace))


def run(spec, evidence, env_cls, mj, codec, policies, prepare_history, success_predicate):
    """Run exactly the supplied plan once and return the committed aggregate."""
    roots, slots, sources = validate_spec(spec)
    if any((evidence / name).exists() for name in ('BUDGET.json', 'PAIR_LABELS.json')) or any(evidence.glob('CUT_*.npz')):
        raise FileExistsError('Existing A04 evidence must be reconciled without replay')
    spec = dict(spec, deadline_monotonic=min(spec['deadline_monotonic'], time.monotonic()+spec['active_seconds']))
    budget = PairBudget(evidence, spec)
    saved, missing, outcomes, branch_evidence = {}, {}, {}, {}
    failure = None
    env = None

    def publish(status):
        rows = []
        for slot in slots:
            cut, meta, _ = saved.get(slot.cut_id, (None, None, None))
            found = outcomes.get(slot.cut_id, {})
            row = paired_label(slot, cut, continue_outcome=found.get('continue'), replace_outcome=found.get('replace'),
                               cut_missing_reason=(missing.get(slot.cut_id, 'CUT_NOT_RUN') if cut is None else None))
            branches = branch_evidence.get(slot.cut_id, {})
            rows.append(dict(slot=asdict(slot), features=meta['features'] if meta else None, label=row.label,
                cut_identity=asdict(cut) if cut else None, missing_reasons=row.missing_reasons,
                branches={action.value: branches.get(action.value, dict(status='NOT_RUN', committed=False,
                    full_success=None, evidence_sha256=None)) for action in AdoptionAction}))
        result = dict(schema=PAIR_SCHEMA, run_id=spec['run_id'], binding=spec['binding'], feature_schema=FEATURE_SCHEMA,
            feature_fields=FEATURE_FIELDS, status=status, failure=failure, rows=rows,
            counts=budget.value, automatic_replay=False)
        commit(evidence / 'PAIR_LABELS.json', result)
        return result

    try:
        budget.guard()
        env = env_cls(spec['scene'], max_steps=NATIVE_HORIZON)
        for root in roots:
            pair = [slot for slot in slots if slot.root_id == root['root_id']]
            capture_root(spec, evidence, budget, env, mj, codec, root, pair, policies[root['head']], sources[root['head']],
                         prepare_history, success_predicate, saved, missing)
            publish('A04_PAIR_COLLECTION_IN_PROGRESS')
        for slot in slots:
            if slot.cut_id not in saved:
                continue
            for action in AdoptionAction:
                budget.guard()
                outcome, record = run_branch(spec, evidence, budget, env, mj, codec, saved[slot.cut_id], action,
                                              policies[slot.head], prepare_history, success_predicate)
                outcomes.setdefault(slot.cut_id, {})[action.value] = outcome
                branch_evidence.setdefault(slot.cut_id, {})[action.value] = record
                publish('A04_PAIR_COLLECTION_IN_PROGRESS')
                if outcome.status == 'TECHNICAL_UNKNOWN':
                    raise Boundary(outcome.reason)
    except Exception as error:
        failure = f'{type(error).__name__}: {error}'[:1200]
    finally:
        if env is not None:
            try:
                env.close()
            except Exception as error:
                failure = failure or f'{type(error).__name__}: {error}'[:1200]
    if budget.counts['optimizer_updates'] != 0:
        raise ValueError('A04 collection must finish with zero optimizer updates')
    return publish('A04_PAIR_COLLECTION_INCOMPLETE' if failure else 'A04_PAIR_COLLECTION_COMPUTED')
