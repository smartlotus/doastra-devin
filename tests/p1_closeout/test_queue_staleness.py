"""CPU tests; the oracle for the ensemble replay is rollout itself."""
import numpy as np
import pytest

from research.queue_staleness import (
    COEFFICIENT, HORIZON, discarded_tail, ensemble_replay, ensemble_weights,
    normalized_weights, plan_shift,
)
from research.skill_recovery.rollout import TemporalEnsemble


def per_step_chunks(calls=12, seed=7):
    rng = np.random.default_rng(seed)
    return np.arange(calls, dtype=np.int64), rng.normal(size=(calls, HORIZON, 2))


def sliding_plan(calls, offset=None):
    """Chunks that each continue one underlying sequence, plus a lane offset.

    ``chunk[i][lane]`` is the same absolute step as ``chunk[i+1][lane-1]``, so
    without an offset the plan shifts by exactly zero.
    """
    values = 0.3 * np.arange(calls + HORIZON)
    rows = [values[i:i + HORIZON] for i in range(calls)]
    chunks = np.stack([np.stack([row, -row], axis=1) for row in rows], dtype=np.float64)
    if offset is not None:
        chunks = chunks + np.asarray(offset, dtype=np.float64)[None, :, None]
    return np.arange(calls, dtype=np.int64), chunks


def executed_from_ensemble(steps, chunks):
    ensemble = TemporalEnsemble(HORIZON, COEFFICIENT)
    actions = []
    for index, start in enumerate(steps):
        ensemble.add(int(start), chunks[index])
        actions.append(ensemble.action(int(start)))
    return np.asarray(actions, dtype=np.float64)


def test_recency_weight_is_almost_flat_at_the_shipped_coefficient():
    weights = ensemble_weights()
    assert len(weights) == HORIZON and weights[0] == 1.0
    # At coeff 0.01 the oldest lane keeps >95% weight, so h1_te smooths the
    # plan rather than preferring the freshest prediction.
    assert weights[-1] > 0.95, weights
    shares = normalized_weights()
    assert max(shares) - min(shares) < 0.02, shares
    assert ensemble_weights(coefficient=1.0)[-1] < 0.01, 'test must react to the coefficient'


def test_ensemble_replay_matches_the_real_temporal_ensemble():
    steps, chunks = per_step_chunks()
    report = ensemble_replay(steps, chunks, executed_from_ensemble(steps, chunks))
    assert report['matches'], report
    assert report['max_abs_error'] < 1e-12
    assert report['max_covering_predictions'] == HORIZON
    assert report['mean_covering_predictions'] > 1.0


def test_ensemble_replay_is_broken_by_one_tampered_lane():
    steps, chunks = per_step_chunks()
    executed = executed_from_ensemble(steps, chunks)
    tampered = chunks.copy()
    tampered[3, 2] += 0.5
    report = ensemble_replay(steps, tampered, executed)
    assert not report['matches']
    assert report['max_abs_error'] > 0.05


def test_ensemble_replay_rejects_a_gap_in_predictions():
    steps, chunks = per_step_chunks()
    executed = executed_from_ensemble(steps, chunks)
    with pytest.raises(ValueError, match='every step'):
        ensemble_replay(steps[[0, 1, 3]], chunks[[0, 1, 3]], executed)
    with pytest.raises(ValueError, match='does not cover'):
        ensemble_replay(steps, chunks, executed[:int(steps[-1])])


def test_plan_shift_is_zero_for_a_sliding_plan_and_exact_otherwise():
    steps, chunks = sliding_plan(6)
    assert plan_shift(steps, chunks)['mean_abs_shift'] == pytest.approx(0.0, abs=1e-12)
    offset = [0.0, 0.02, 0.06, 0.06, 0.02, 0.0]
    observed = plan_shift(*sliding_plan(6, offset))
    expected = [abs(offset[lane] - offset[lane + 1]) for lane in range(HORIZON - 1)]
    assert observed['mean_lane_abs_shift'] == [pytest.approx(value) for value in expected]
    assert observed['pairs'] == 5


def test_plan_shift_refuses_a_queued_arm():
    steps, chunks = sliding_plan(6)
    queued = np.arange(0, 12, 2)
    with pytest.raises(ValueError, match='per-step'):
        plan_shift(queued, chunks[:6])


def test_discarded_tail_counts_only_lanes_never_executed():
    steps = np.arange(4)
    lane_value = np.arange(HORIZON, dtype=np.float64) * 0.1
    ramp = np.tile(lane_value[:, None], (len(steps), 1, 2))
    one = discarded_tail(steps, ramp, 1)
    assert one['discarded_lanes'] == HORIZON - 1
    assert one['mean_abs_discarded'] == pytest.approx(float(np.mean(
        [abs(lane_value[lane] - lane_value[0]) for lane in range(1, HORIZON)])))
    three = discarded_tail(steps, ramp, 3)
    assert three['mean_abs_discarded'] == pytest.approx(float(np.mean(
        [abs(lane_value[lane] - lane_value[2]) for lane in range(3, HORIZON)])))
    with pytest.raises(ValueError, match='inside the horizon'):
        discarded_tail(steps, ramp, HORIZON)
