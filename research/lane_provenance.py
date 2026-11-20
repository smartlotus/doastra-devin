"""Mainline lane-provenance instrumentation for a FUTURE execution identity.

Composes the existing budget/progress `on_replan` callback with the package's ChunkCapture, and turns a
committed episode's executed actions into a lane-by-lane reconciliation. Nothing here retrofits a frozen
run: rollout.trajectory never persisted generated chunks, and closed-loop replay is not camera-faithful.
"""
from __future__ import annotations

import numpy as np
from research.diagnostics_20261010.chunk_provenance import ChunkCapture

PROVENANCE_ARRAYS = ('captured_replan_steps', 'captured_predicted_chunks')


def instrument(on_replan=None, *, horizon: int = 6, action_dim: int = 2):
    """Return (callback, capture). The callback records the chunk verbatim, then forwards the event.

    Forwarding keeps the run's existing budget/progress accounting alive; a consumer that edits the
    predicted chunk inside the event is a protocol violation and aborts instead of silently drifting.
    """
    capture = ChunkCapture(horizon=horizon, action_dim=action_dim)

    def composed(event):
        step = int(event['step'])
        verbatim = np.array(event['chunk'], dtype=np.float64, copy=True)
        capture.on_replan({'step': step, 'chunk': verbatim})
        if on_replan is not None:
            on_replan(event)
        if not np.array_equal(np.asarray(event['chunk'], dtype=np.float64), verbatim):
            raise ValueError('on_replan consumer mutated the predicted chunk at step %d' % step)

    return composed, capture


def finalize(capture, arrays, *, atol: float = 1e-6):
    """Reconcile executed actions against captured lanes and return the arrays a new identity may commit."""
    executed = np.asarray(arrays.get('action_xy', np.zeros((0, capture.action_dim))), dtype=np.float64)
    report = capture.compare_to_executed(executed, atol=atol)
    if not report['matches']:
        raise ValueError('lane provenance mismatch: max abs error %.3e at %d executed steps' %
                         (report['max_abs_error'], report['executed_steps']))
    captured = capture.arrays()
    if captured['captured_predicted_chunks'].shape[0] != len(captured['captured_replan_steps']):
        raise ValueError('captured chunk/step count diverged')
    merged = dict(arrays)
    merged.update(captured)
    return merged, report


def reconcile(saved_arrays, *, atol: float = 1e-6):
    """CPU-only re-check of a provenance artifact already committed under a new identity."""
    missing = [name for name in PROVENANCE_ARRAYS if name not in saved_arrays]
    if missing:
        raise ValueError('provenance arrays absent: ' + ','.join(missing))
    steps = np.asarray(saved_arrays['captured_replan_steps'])
    chunks = np.asarray(saved_arrays['captured_predicted_chunks'])
    if len(steps) != len(chunks):
        raise ValueError('captured call count mismatch')
    capture = ChunkCapture(horizon=chunks.shape[1] if chunks.ndim == 3 else 0,
                           action_dim=chunks.shape[2] if chunks.ndim == 3 else 0)
    for step, chunk in zip(steps, chunks):
        capture.on_replan({'step': int(step), 'chunk': chunk})
    return capture.compare_to_executed(np.asarray(saved_arrays['action_xy'], dtype=np.float64), atol=atol)
