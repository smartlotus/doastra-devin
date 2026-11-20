"""Opt-in lossless chunk/lane provenance for FUTURE execution identities.

Use existing rollout.trajectory(on_replan=...) to record generated chunks. The
capture never edits model outputs or actions. Do not retrofit to frozen runs.
"""
from __future__ import annotations

import hashlib
import numpy as np


def _digest(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


class ChunkCapture:
    def __init__(self, horizon: int = 6, action_dim: int = 2):
        if horizon < 1 or action_dim < 1:
            raise ValueError('positive horizon and action_dim required')
        self.horizon = int(horizon)
        self.action_dim = int(action_dim)
        self._steps: list[int] = []
        self._chunks: list[np.ndarray] = []

    def on_replan(self, event: dict) -> None:
        """Call from trajectory(..., on_replan=...) after a generated chunk."""
        step = int(event['step'])
        chunk = np.asarray(event['chunk'])
        if chunk.shape != (self.horizon, self.action_dim):
            raise ValueError('unexpected predicted chunk shape')
        if not np.isfinite(chunk).all():
            raise ValueError('nonfinite predicted chunk')
        if (self._steps and step <= self._steps[-1]) or (not self._steps and step != 0):
            raise ValueError('replan steps must start at zero and increase')
        self._steps.append(step)
        self._chunks.append(np.array(chunk, dtype=np.float64, copy=True))

    def arrays(self) -> dict:
        """Separate arrays for new source identity, not a change to old traces."""
        return {
            'captured_replan_steps': np.asarray(self._steps, dtype=np.int64),
            'captured_predicted_chunks': (np.stack(self._chunks) if self._chunks
                                         else np.zeros((0, self.horizon, self.action_dim))),
        }

    def compare_to_executed(self, executed, *, atol: float = 1e-6) -> dict:
        """Compare actual executed lanes to the chunks that generated them.

        Checks piecewise chunk indexing, not causal learning or better success.
        Assumes each segment starts at a replan and executes the next lanes in
        order. Correct for the existing H6 and H1 modes in rollout.trajectory.
        """
        actions = np.asarray(executed, dtype=np.float64)
        if actions.ndim != 2 or actions.shape[1] != self.action_dim:
            raise ValueError('executed action array shape mismatch')
        if not np.isfinite(actions).all():
            raise ValueError('nonfinite executed actions')
        if len(actions) == 0 and not self._steps:
            return {'segments': 0, 'executed_steps': 0, 'lane_counts': {}, 'matches': True,
                    'max_abs_error': 0.0, 'mean_abs_error': 0.0, 'captured_sha256': None}
        if not self._steps or self._steps[0] != 0 or self._steps[-1] >= len(actions):
            raise ValueError('capture missing initial replan or last replan not executed')
        parts, offsets = [], []
        for i, start in enumerate(self._steps):
            stop = self._steps[i + 1] if i + 1 < len(self._steps) else len(actions)
            segment_len = stop - start
            if not 1 <= segment_len <= self.horizon:
                raise ValueError(f'cannot map segment {i} to a {self.horizon}-lane chunk')
            parts.append(self._chunks[i][:segment_len])
            offsets.extend(range(segment_len))
        predicted = np.concatenate(parts, axis=0)
        if predicted.shape != actions.shape:
            raise ValueError('predicted/executed length mismatch')
        delta = np.abs(predicted - actions)
        return {
            'segments': len(self._steps),
            'executed_steps': len(actions),
            'lane_counts': {str(i): offsets.count(i) for i in range(self.horizon) if i in offsets},
            'matches': bool(np.all(delta <= atol)),
            'max_abs_error': float(delta.max()),
            'mean_abs_error': float(delta.mean()),
            'captured_sha256': _digest(self.arrays()['captured_predicted_chunks']),
            'atol': atol,
            'scope': 'exact generated-chunk to executed-action accounting; requires opt-in NEW run',
        }


def compare_saved_arrays(captured_replan_steps, captured_predicted_chunks, action_xy, *, atol=1e-6) -> dict:
    """Validate chunk provenance collected in a future run (CPU-only)."""
    chunks = np.asarray(captured_predicted_chunks)
    if chunks.ndim != 3:
        raise ValueError('expected [calls,horizon,action_dim] chunk array')
    capture = ChunkCapture(chunks.shape[1], chunks.shape[2])
    steps = np.asarray(captured_replan_steps)
    if len(steps) != len(chunks):
        raise ValueError('captured calls mismatch')
    for step, chunk in zip(steps, chunks):
        capture.on_replan({'step': int(step), 'chunk': chunk})
    return capture.compare_to_executed(action_xy, atol=atol)
