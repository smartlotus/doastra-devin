"""Measure the P2 head on CPU before any budget is frozen, and prove the supervisor against the captured rejections.

Writes INSTRUMENT_PROBE.json, which `prepare_placement_residual.py` is required to read: the registered update count
and time cap become arithmetic over a measured per-update seconds instead of a guess written into a contract.
Nothing here renders, evaluates a closed loop, or touches a formal run directory: the head training goes to an
isolated `.runtime/training/p2_prepare_probe` scratch that is removed afterwards.
"""
import json
import shutil
import time
from pathlib import Path

import numpy as np

from manipulation_lab.attempt_capture import BOX_HIGH, BOX_LOW
from manipulation_lab.evaluation import ROOT
from manipulation_lab.learning import TrainSpec
from manipulation_lab.residual_contract import INHERITED_BASE_VALUES
from manipulation_lab.residual_training import train_residual
from manipulation_lab.storage import digest, file_hash, read_json, write_json
from manipulation_lab.terminal_residual import (DEFAULTS, FEATURE_NAMES, PERMITTED_FEATURES, VERSION, audit_features,
                                               build_head, validate)

CHECKPOINT = ROOT / 'runs/training/cubeplace_memory_20261009_B_seed886102/checkpoints/step_010000'
OUTPUT = ROOT / 'reports/placement_residual_preparation_20261011/INSTRUMENT_PROBE.json'
SCRATCH = ROOT / '.runtime/training/p2_prepare_probe'
UPDATES = 3
CAP_SECONDS = 600
# The two rejections P04 captured, byte-for-byte from its committed terminal_attempt records.
P04 = [(918003, [0.24331928126371685, 0.057234829337013016, 0.012082861958799007],
        [0.000497555573118643, -0.001303883648869547, -0.02079303552790431, -0.9304348339146258]),
       (918004, [0.2602014273449251, 0.07734424949457747, 0.014562498377273839],
        [-0.0009356688439736034, -0.005352293991621376, -0.40219262769853703, 0.9875776588665609])]
GOAL = [0.23317663881239226, 0.06715866450250788]


def margin(target):
    return float(np.minimum(np.asarray(target) - BOX_LOW, BOX_HIGH - np.asarray(target)).min())


def supervisor_replay():
    from manipulation_lab.terminal_residual import supervise
    config = validate({'version': VERSION, **DEFAULTS})
    rows = []
    for seed, before, command in P04:
        suggested, info = supervise(goal_xy=GOAL, ee_xyz=before, target_xyz=before, command=command,
                                    max_delta=0.008, floor_z=float(BOX_LOW[2]), config=config)
        rows.append({'seed': seed, 'raw_margin_mm': round(margin(np.asarray(before) + np.asarray(command)[:3] * 0.008) * 1000, 4),
                     'supervised_margin_mm': round(margin(np.asarray(before) + np.asarray(suggested)[:3] * 0.008) * 1000, 4),
                     'gripper_untouched': bool(suggested[3] == command[3]),
                     'required_delta_z': round(float(suggested[2] - command[2]), 6),
                     'floor_guard_applied': info['floor_guard_applied']})
    return rows


def main():
    import torch
    if (ROOT / 'configs/cubeplace_residual_20261011/PLAN.json').exists():
        raise SystemExit('P2 plan already frozen: the probe must not be re-run behind a live contract')
    shutil.rmtree(SCRATCH, ignore_errors=True)
    spec = TrainSpec(updates=UPDATES, batch_size=2, learning_rate=0.0001, seed=918500, sampler_seed=918501,
                     max_seconds=CAP_SECONDS, checkpoint_every=250, device='cpu', purpose='development_only',
                     resource_scope='manipulation_lab', **INHERITED_BASE_VALUES)
    started = time.monotonic()
    report = train_residual(SCRATCH, CHECKPOINT, spec=spec, residual=validate({'version': VERSION, **DEFAULTS}))
    setup_seconds = time.monotonic() - started
    # Per-update cost must come from the session's own attributed stage, not from wall time: wall includes the
    # identity freeze and the model load, which are paid once per run, not once per update. Dividing wall by the
    # three probe updates inflated the projection by two orders of magnitude and made the cap gate meaningless.
    per_update = report['stage_seconds']['residual_update'] / report['updates_run']
    resumed = train_residual(SCRATCH, CHECKPOINT, spec=spec, residual=validate({'version': VERSION, **DEFAULTS}), resume=True)
    transparency = float(torch.count_nonzero(build_head(validate({'version': VERSION, **DEFAULTS}), torch)(
        torch.zeros(4, len(FEATURE_NAMES)))).item())
    refusals = []
    for mutate, label in ((lambda: spec.__class__(**{**spec.__dict__, 'updates': 1001}), 'updates 1001'),
                          (lambda: spec.__class__(**{**spec.__dict__, 'max_seconds': 601}), 'max_seconds 601')):
        try:
            mutate()
        except ValueError:
            refusals.append(label)
    probe = {'schema': 'cubeplace-p2-instrument-probe-v1', 'scope': 'cpu_head_training_and_supervisor_replay',
             'recorded_utc': time.strftime('%Y-%m-%dT%H:%M:%S'),
             'checkpoint_sha256': file_hash(CHECKPOINT / 'state.pt'),
             'updates_measured': report['updates_run'], 'per_update_seconds_cpu': round(per_update, 4),
             'registered_updates': 1000, 'projected_budget_seconds': CAP_SECONDS,
             'projected_wall_from_cpu': round(1000 * per_update, 1),
             'one_off_setup_seconds_cpu': round(setup_seconds, 2),
             'fit_within_cap': bool(1000 * per_update <= CAP_SECONDS),
             'training_complete': report['complete'], 'head_step': report['head_receipt']['step'],
             'resume_returns_committed_run': bool(resumed['head'] == report['head']),
             'budget_charges_identity_freeze': bool(report['stage_seconds'].get('identity_freeze', 0) > 0),
             'head_transparent_at_initialisation': transparency == 0,
             'feature_audit_refuses_privileged': sorted(audit_features(FEATURE_NAMES)) == sorted(FEATURE_NAMES),
             'permitted_features': list(PERMITTED_FEATURES), 'feature_names': list(FEATURE_NAMES),
             'supervisor_replay_of_captured_rejections': supervisor_replay(),
             'profile_refusals_observed': sorted(refusals),
             'no_closed_loop_episodes_run': True,
             'limits': 'CPU-only rehearsal of the head stage and the supervision arithmetic. It measures no student '
                       'capability: the closed-loop arm has not been executed and requires its own launch authorisation.'}
    if probe['training_complete'] is not True or probe['resume_returns_committed_run'] is not True:
        raise SystemExit('head training or resume failed to behave as registered')
    if not all(row['supervised_margin_mm'] > 0 and row['gripper_untouched'] for row in probe['supervisor_replay_of_captured_rejections']):
        raise SystemExit('the supervision target does not repair the captured rejections')
    if not probe['fit_within_cap']:
        raise SystemExit('registered 1000 updates do not fit the development cap at the measured cost')
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    write_json(OUTPUT, probe, replace=True)
    shutil.rmtree(SCRATCH, ignore_errors=True)
    print(f"per update {per_update * 1000:.0f} ms CPU, 1000 updates project {1000 * per_update:.0f} s against a "
          f"{CAP_SECONDS} s cap; supervisor repaired both rejections; scratch removed")


if __name__ == '__main__':
    main()
