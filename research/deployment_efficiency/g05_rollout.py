"""G05 rollout and latency: the compact student inside the real PushT loop.

The closed-loop contract is deliberately the *same* one the teacher was measured
under: the same simulator, the same reset rule, the same truth predicate, the
same 1000-step cap, the same one-attempt-per-reset accounting. The only
difference is which policy produces the actions.

Two properties make that sentence true, and both were missing before the G05R
serving repair (``research/deployment_efficiency/g05_protocol.py``,
``serving_contract``):

* **the history is pushed, not frozen.** Every observation the simulator returns
  is appended to the two-frame buffer before the next planning call, so the
  window handed to the policy at step ``k`` is ``(o[k-1], o[k])`` - the same
  window LeRobot's ``populate_queues`` hands the teacher. The first window is
  padded by replicating the oldest real frame, which is also what
  ``populate_queues`` does on the first step.
* **the executed chunk is executed.** One chunk generation fills an action queue
  with the registered ``executed_chunk_length`` actions; the loop pops exactly
  one action per environment step and generates a new chunk only when the queue
  is empty - LeRobot's ``select_action`` semantics.

The student's chunk is emitted in absolute episode time (lane 0 is ``a[t]``,
because that is the expert lane it was trained against), so its served slice is
``[0, executed_chunk_length)``. The teacher's raw horizon carries one extra past
lane, so its served slice is ``[n_obs_steps-1, ...)``. Both slices are read from
the protocol through ``serving_slice_student`` / ``serving_slice_teacher``; no
call site may hard-code either.

Latency is measured with one real full-chunk forward per sample and CUDA
synchronised on both sides; queue pops are timed separately and never
substituted for a generation.
"""
from __future__ import annotations

import time
from pathlib import Path

from research.deployment_efficiency import g05_protocol as protocol_mod

ROOT = Path(__file__).resolve().parents[2]

CAMERAS = ('cam_top', 'cam_side')
STATE_NAMES = ('Rotation', 'Pitch', 'Elbow', 'Wrist_Pitch', 'Wrist_Roll')


def conditions():
    rows = [{'id': 'home', 'kind': 'home', 'delta': [0.0, 0.0]}]
    for kind in ('target', 'object', 'joint'):
        for axis in (0, 1):
            for millimetres in (-40, -20, -10, 10, 20, 40):
                delta = [0.0, 0.0]
                delta[axis] = millimetres / 1000
                rows.append({'id': f"{kind}_{'xy'[axis]}_"
                                   f"{'m' if millimetres < 0 else 'p'}"
                                   f"{abs(millimetres):03d}",
                             'kind': kind, 'delta': delta})
    rows.append({'id': 'target_x_m0517', 'kind': 'target', 'delta': [-0.0517, 0.0]})
    return rows


class History:
    """Two-frame observation window with the served fill rule."""

    def __init__(self, n_obs_steps=2):
        self.n_obs_steps = int(n_obs_steps)
        self.frames = []

    def reset(self, observation=None):
        self.frames = []
        if observation is not None:
            self.push(observation)

    def push(self, observation):
        self.frames.append(observation)
        if len(self.frames) > self.n_obs_steps:
            self.frames = self.frames[-self.n_obs_steps:]

    def window(self):
        if not self.frames:
            raise ValueError('history is empty; reset with an observation first')
        frames = list(self.frames)
        while len(frames) < self.n_obs_steps:
            frames.insert(0, frames[0])
        return frames


class StudentPolicyServer:
    """Loads one compact-student checkpoint and serves full action chunks."""

    def __init__(self, protocol, contract, checkpoint, *, device='cuda'):
        import torch
        from research.deployment_efficiency import g05_student as student_mod
        self.protocol = protocol
        self.contract = contract
        self.device = device
        self.torch = torch
        self.model = student_mod.build_student(protocol['student'], contract, device=device)
        state = student_mod.load_checkpoint(checkpoint, self.model)
        self.checkpoint = str(checkpoint)
        self.step = int(state['step'])
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    def chunk(self, window):
        """One full-chunk generation from a two-frame window of raw frames."""
        import numpy as np
        torch = self.torch
        top = np.stack([np.asarray(frame['cam_top']) for frame in window])
        side = np.stack([np.asarray(frame['cam_side']) for frame in window])
        state = np.asarray([float(window[-1][name]) for name in STATE_NAMES],
                           dtype=np.float32)
        images = {}
        for camera, block in (('cam_top', top), ('cam_side', side)):
            tensor = torch.from_numpy(np.ascontiguousarray(
                block.transpose(0, 3, 1, 2)).astype(np.float32) / 255.0).to(self.device)
            images[camera] = self.contract.normalize_images(camera, tensor).unsqueeze(0)
        batch = {'images': images,
                 'state': self.contract.normalize_state(
                     torch.from_numpy(state).to(self.device)).unsqueeze(0)}
        with torch.inference_mode():
            prediction = self.model.forward(batch)
        return prediction[0].detach().cpu().numpy()

    def synchronize(self):
        if self.device == 'cuda' and self.torch.cuda.is_available():
            self.torch.cuda.synchronize()


def history_depth(protocol):
    """The registered observation history depth, read from the protocol."""
    return int(protocol['information_contract']['n_obs_steps'])


def served_actions(chunk, protocol):
    """Lanes of one generated student chunk that the closed loop may execute.

    Returns the served block and the slice it came from. The slice comes from
    :func:`g05_protocol.serving_slice_student`; hard-coding ``0:6`` here would be
    exactly the kind of second source of truth the repair removed.
    """
    import numpy as np
    start, end = protocol_mod.serving_slice_student(protocol)
    value = np.asarray(chunk)
    served = value[start:end]
    if served.shape != (end - start, 2):
        raise ValueError(f'served student actions {served.shape} do not match the '
                         f'registered executed_chunk_length {end - start}')
    return served, (start, end)


def rollout(backend, server, unit, *, max_steps=1000, warmup=True):
    """One closed-loop episode; mirrors ``RealBackend.episode`` accounting.

    The episode runs the registered serving contract: the observation history is
    pushed every step and the executed chunk is drained one action per
    environment step. ``generations`` therefore counts chunk generations, which
    is ``ceil(steps / executed_chunk_length)`` unless the episode ends early.
    """
    torch = backend.torch
    np = backend.np
    protocol = server.protocol
    condition = unit['condition_row']
    seed = int(unit['reset_seed'])
    inference_seed = int(unit['inference_seed'])
    depth = history_depth(protocol)
    measured = int(protocol['information_contract']['executed_chunk_length'])
    horizon = int(protocol['information_contract']['horizon'])

    backend.env.max_steps = max_steps
    observation = backend.reset(condition, seed)
    if warmup:
        server.synchronize()
    # The served teacher warms up outside the measured rollout and resets its
    # RNG afterwards; the student is deterministic, so only the history and the
    # environment are re-created here.
    import random
    random.seed(inference_seed)
    np.random.seed(inference_seed)
    torch.manual_seed(inference_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(inference_seed)

    observation = backend.reset(condition, seed)
    history = History(depth)
    history.reset(observation)
    start = time.perf_counter()
    states = [backend.truth(observation)]
    actions, latencies, queue_pops = [], [], []
    initial = states[0]['dxy'] <= 0.015 and states[0]['yaw_error_deg'] <= 5
    success = False
    queue = []
    generation_slices = []
    for _ in range(max_steps):
        if not queue:
            window = history.window()
            if backend.device.type == 'cuda':
                torch.cuda.synchronize()
            begin = time.perf_counter()
            chunk = server.chunk(window)
            if backend.device.type == 'cuda':
                torch.cuda.synchronize()
            latencies.append((time.perf_counter() - begin) * 1000.0)
            if chunk.shape != (horizon, 2) or not np.isfinite(chunk).all():
                raise ValueError('non-finite or mis-shaped student chunk')
            served, index = served_actions(chunk, protocol)
            if not np.isfinite(served).all():
                raise ValueError('non-finite served student action')
            generation_slices.append([int(index[0]), int(index[1])])
            # One action per environment step, then replan: LeRobot refills the
            # action queue only when it is empty.
            queue = [np.asarray(action) for action in served]
        pop_begin = time.perf_counter()
        action = queue.pop(0)
        queue_pops.append((time.perf_counter() - pop_begin) * 1000.0)
        observation, _reward, terminated, truncated, _info = backend.env.step(action)
        # The repair: the observation the simulator just produced enters the
        # window the next planning call sees. Without this the policy plans from
        # the reset frame for the whole episode.
        history.push(observation)
        current = backend.truth(observation)
        success = current['dxy'] <= 0.015 and current['yaw_error_deg'] <= 5
        if bool(terminated) != bool(success):
            raise ValueError('truth predicate disagrees with the environment')
        states.append(current)
        actions.append(action)
        if success or truncated:
            break
    steps = len(actions)
    generations = len(latencies)
    last = states[-1]
    row = {'steps': int(steps), 'success': bool(success), 'initial_success': bool(initial),
           'valid': not bool(initial),
           'timeout': (not bool(success)) and steps >= max_steps,
           'wall_s': float(time.perf_counter() - start), 'policy_calls': int(steps),
           'generations': int(generations),
           'executed_actions_per_generation': int(measured),
           'served_slice': list(protocol_mod.serving_slice_student(protocol)),
           'generation_slices': generation_slices,
           'latency_ms_p50': float(np.percentile(latencies, 50)) if latencies else None,
           'latency_ms_p95': float(np.percentile(latencies, 95)) if latencies else None,
           'latency_scope': 'full-chunk generation only; queue pops reported separately',
           'queue_pop_ms_p95': float(np.percentile(queue_pops, 95)) if queue_pops else None,
           'final_dxy': float(last['dxy']),
           'final_dx': float(last['block_xy'][0] - last['target_xy'][0]),
           'final_dy': float(last['block_xy'][1] - last['target_xy'][1]),
           'final_yaw_error_deg': float(last['yaw_error_deg']),
           'coverage': float(last['coverage'])}
    return row


def measure_student_latency(server, prepared_observations, *, protocol, observations,
                            rounds=None, warmups=None, measurements=None):
    """Batch=1 latency of the compact student on pinned real observations."""
    import numpy as np
    spec = protocol['student']
    rounds = spec['latency_rounds'] if rounds is None else rounds
    warmups = spec['latency_warmups'] if warmups is None else warmups
    measurements = spec['latency_measurements'] if measurements is None else measurements
    history = History(history_depth(protocol))
    history.reset(prepared_observations[0])
    samples, queue_pops, per_round = [], [], []
    for round_index in range(rounds):
        for _ in range(warmups):
            server.chunk(history.window())
        server.synchronize()
        for index in range(measurements):
            observation = prepared_observations[index % len(prepared_observations)]
            history.push(observation)
            if server.device == 'cuda':
                server.torch.cuda.synchronize()
            begin = time.perf_counter()
            server.chunk(history.window())
            if server.device == 'cuda':
                server.torch.cuda.synchronize()
            samples.append((time.perf_counter() - begin) * 1000.0)
            pop_begin = time.perf_counter()
            queue_pops.append((time.perf_counter() - pop_begin) * 1000.0)
        per_round.append(sum(samples[-measurements:]) / measurements)
    summary = _quantiles(samples)
    summary['queue_pop_ms'] = _quantiles(queue_pops)
    summary['per_round_mean_ms'] = [round(value, 4) for value in per_round]
    summary['nfe_per_measurement'] = 1
    summary['scope'] = ('observation normalization + full-chunk forward + host copy, '
                        'CUDA synchronised on both sides')
    return summary


def _quantiles(values):
    ordered = sorted(float(value) for value in values)
    if not ordered:
        raise ValueError('no measurements')
    def pick(fraction):
        index = min(len(ordered) - 1, max(0, int(round(fraction * (len(ordered) - 1)))))
        return ordered[index]
    return {'count': len(ordered), 'min': ordered[0], 'p50': pick(0.50),
            'p95': pick(0.95), 'max': ordered[-1],
            'mean': sum(ordered) / len(ordered)}
