"""CPU tests for the mainline lane-provenance patch, run against the real rollout.trajectory.

Proves the capture reconciles lane-by-lane on both existing modes, forwards the run's own callback, and
that observation-window behaviour is visible rather than assumed. Synthetic backend and server only: no
simulator, no weights, no GPU, no project data.
"""
from types import SimpleNamespace
import numpy as np
import pytest
from research import lane_provenance as lp
from research.skill_recovery import rollout


class Backend:
    """Time-driven stub: success at STOP tick, observation changes every step, action-insensitive."""

    STOP = 12

    def __init__(self):
        self.env = self
        self.ee = 2
        self.max_steps = 1000
        self.tick = 0
        self.device = SimpleNamespace(type='cpu')
        self.torch = SimpleNamespace(manual_seed=lambda _: None,
                                     cuda=SimpleNamespace(is_available=lambda: False,
                                                          manual_seed_all=lambda _: None))
        self.model = SimpleNamespace(body=lambda _: SimpleNamespace(id=1))

    def reset(self, condition, seed):
        self.tick = 0
        return self.obs()

    def obs(self):
        image = np.clip(np.arange(192, dtype='uint8').reshape(8, 8, 3) + self.tick * 5, 0, 255)
        return {'tick': self.tick, 'cam_top': image, 'cam_side': image.copy()}

    def step(self, action):
        self.tick += 1
        return self.obs(), 0.0, self.tick == self.STOP, False, {}

    def truth(self, obs):
        done = obs['tick'] == self.STOP
        return {'dxy': 0.01 if done else 0.1, 'yaw_error_deg': 0.0 if done else 8.0,
                'block_yaw': 0.0 if done else 0.14, 'target_yaw': 0.0,
                'block_xy': np.zeros(2), 'target_xy': np.ones(2) * 0.1,
                'ee_xy': np.zeros(2), 'joint_state': np.zeros(5)}


class Server:
    """Chunk rows encode the tick of the conditioning frame, so a stale window is detectable."""

    def __init__(self):
        self.seen = []

    def synchronize(self):
        pass

    def chunk(self, window):
        tick = int(window[-1]['tick'])
        self.seen.append(tick)
        return np.stack([np.array([0.1 * tick + 0.01 * lane, -0.02 * tick + 0.01 * lane],
                                  dtype=np.float64) for lane in range(6)])


def run_episode(mode, *, block=None):
    backend, server = Backend(), Server()
    forwarded = []

    def progress(event):
        forwarded.append((int(event['step']), np.array(event['chunk'], copy=True)))

    callback, capture = lp.instrument(progress, horizon=6, action_dim=2)
    if block is None:
        trajectory = rollout.trajectory
    else:
        cached = [None]
        calls = [0]
        inner = server.chunk

        def frozen(window):
            index = calls[0]
            calls[0] += 1
            if index % block == 0:
                cached[0] = list(window)
            return inner(cached[0])

        server.chunk = frozen
        trajectory = rollout.trajectory

    row, arrays = trajectory(backend, server, condition={'id': 'home'}, reset_seed=7,
                            inference_seed=7, mode=mode, horizon=6, max_steps=1000,
                            on_replan=callback)
    return row, arrays, capture, forwarded, server


def no_contacts():
    rollout._contact_flags = lambda *args: []


@pytest.fixture(autouse=True)
def restore_contact_flags():
    original = rollout._contact_flags
    yield
    rollout._contact_flags = original


def test_h6_reconciles_every_lane_and_forwarding_survives():
    no_contacts()
    row, arrays, capture, forwarded, server = run_episode('h6')
    assert row['steps'] == 12 and row['success']
    merged, report = lp.finalize(capture, arrays)
    assert report['matches'] is True and report['segments'] == 2
    assert report['lane_counts'] == {str(i): 2 for i in range(6)}
    assert set(lp.PROVENANCE_ARRAYS) <= set(merged)
    assert merged['captured_predicted_chunks'].shape == (2, 6, 2)
    assert [step for step, _ in forwarded] == [0, 6], 'the run callback must still fire on every replan'
    for (step, chunk), recorded in zip(forwarded, merged['captured_predicted_chunks']):
        assert np.array_equal(chunk, recorded), 'capture must store the chunk verbatim'
    assert lp.reconcile(merged)['matches'] is True


def test_h1_is_lane_zero_only_and_every_call_sees_a_fresh_window():
    no_contacts()
    row, arrays, capture, forwarded, server = run_episode('h1')
    assert row['steps'] == 12 and len(forwarded) == 12
    merged, report = lp.finalize(capture, arrays)
    assert report['lane_counts'] == {'0': 12} and report['matches'] is True
    assert server.seen == list(range(12)), 'h1 conditions on the newest frame every step'
    chunks = merged['captured_predicted_chunks']
    assert not np.array_equal(chunks[0], chunks[1]), 'a fresh window must change the generated chunk'


def test_frozen_window_makes_staleness_measurable_instead_of_assumed():
    no_contacts()
    row, arrays, capture, forwarded, server = run_episode('h1', block=6)
    merged, report = lp.finalize(capture, arrays)
    assert report['matches'] is True and report['lane_counts'] == {'0': 12}
    assert server.seen == [0] * 6 + [6] * 6, 'the window must hold inside a block and move across blocks'
    chunks = merged['captured_predicted_chunks']
    assert np.array_equal(chunks[0], chunks[5]) and not np.array_equal(chunks[0], chunks[6]), \
        'within-block equality and across-block difference are both required, or the test is vacuous'


def test_wrong_executed_lane_is_refused_at_finalize_and_visible_in_reconcile():
    no_contacts()
    row, arrays, capture, forwarded, server = run_episode('h6')
    broken = dict(arrays)
    tampered = np.array(arrays['action_xy'], dtype=np.float64)
    tampered[2] += 0.05
    broken['action_xy'] = tampered
    with pytest.raises(ValueError, match='lane provenance mismatch'):
        lp.finalize(capture, broken)


def test_missing_capture_cannot_be_reconciled_against_executed_actions():
    no_contacts()
    row, arrays, capture, forwarded, server = run_episode('h6')
    empty = lp.ChunkCapture(horizon=6, action_dim=2)
    with pytest.raises(ValueError, match='capture missing initial replan'):
        lp.finalize(empty, arrays)


def test_absent_provenance_arrays_are_reported_not_invented():
    with pytest.raises(ValueError, match='provenance arrays absent'):
        lp.reconcile({'action_xy': np.zeros((3, 2))})


def test_a_consumer_that_edits_the_predicted_chunk_aborts_the_episode():
    backend, server = Backend(), Server()
    no_contacts()

    def mutator(event):
        event['chunk'][0][0] = 9.0

    callback, capture = lp.instrument(mutator, horizon=6, action_dim=2)
    with pytest.raises(ValueError, match='mutated the predicted chunk'):
        rollout.trajectory(backend, server, condition={'id': 'home'}, reset_seed=7,
                           inference_seed=7, mode='h6', horizon=6, max_steps=1000,
                           on_replan=callback)
