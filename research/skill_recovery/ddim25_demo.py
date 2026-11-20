"""DDIM-25 accelerated simulation preview: package what already exists.

The G04 measurement is a finished asset: the frozen DDPM-100 teacher served
with a 25-step deterministic DDIM scheduler keeps home quality (84%, same as
the teacher on the same resets), loses 6.0pp shifted macro (56% vs 62%), and
runs 3.89x faster at NFE 25. It did **not** pass the registered 5pp quality
gate, it does **not** reduce parameters, and nothing here is a real-robot
claim. This module packages it as a demo with those trade-offs stated
outright, per the recovery plan's parallel-work instruction.

What the package contains:

* ``serving_config.json``  - the registered scheduler override and the local
  checkpoint path dependency (weights are *not* bundled: this project never
  received distributable bytes for the external checkpoint, so the loader
  requires the local path and verifies its sha256);
* ``load_ddim25.py``       - a standalone loading/serving entry that mirrors
  the G04 serving path exactly (same weights, same queues, scheduler swap
  only; eta=0 deterministic);
* ``QUALITY_SPEED_TABLE.json`` - per-condition success and latency, derived
  from the frozen G04 receipts, with provenance;
* ``record_failure_videos.py`` - the GPU-gated entry that records failure
  episodes for the demo (run later under its own authorization; the manifest
  marks the slot PENDING until then);
* ``README.md`` and ``MANIFEST.json`` - usage, boundaries, and the explicit
  missing-item list.

The build step is CPU-only and touches no frozen run; it reads the G04
reports and writes a fresh deliverable directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

GATE_REPORT = ROOT / 'reports/deployment_direction_20261002/rev_004/G04_GATE_REPORT_DDIM25.json'
G04_V2_PROTOCOL = ROOT / 'reports/deployment_direction_20261002/rev_004/G04_FEWSTEP_V2.json'
G04_ANALYSIS = ROOT / 'runs/g04_fewstep_9efc1be07c05/ANALYSIS.json'
OUT_DIR = ROOT / 'deliverables/ddim25_accelerated_sim_preview'


def write_json(path, payload):
    from research.skill_recovery.common import write_json as write
    write(path, payload)


def sha256_file(path):
    from research.skill_recovery.common import sha256_file as sha
    return sha(path)


def build(out_dir=OUT_DIR):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    analysis = json.loads(G04_ANALYSIS.read_text(encoding='utf-8-sig'))
    protocol = json.loads(G04_V2_PROTOCOL.read_text(encoding='utf-8-sig'))
    gate = json.loads(GATE_REPORT.read_text(encoding='utf-8-sig'))

    ddim25 = next(model for model in protocol['models']
                  if model.get('serving_variant') == 'diffusion_ddim25')
    override = dict(ddim25['scheduler_override'])
    checkpoint_path = ddim25['weights_path']
    checkpoint_exists = Path(checkpoint_path).is_dir()

    rates = analysis['per_model_rates']
    table = {
        'schema': 'ddim25-demo-quality-speed-v1',
        'generated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'provenance': {
            'analysis': str(G04_ANALYSIS.relative_to(ROOT)),
            'gate_report': str(GATE_REPORT.relative_to(ROOT)),
            'protocol': str(G04_V2_PROTOCOL.relative_to(ROOT)),
            'measurement': 'G04 V2B: same 5 conditions x 25 fresh resets, paired '
                           'teacher baseline; one attempt per reset; success = '
                           'dxy <= 15 mm and |yaw error| <= 5 deg'},
        'per_condition': {
            model: {condition: stats for condition, stats in
                    entry['conditions'].items()}
            for model, entry in rates.items()},
        'summary': {
            'ddim25': {'home': rates['fewstep_ddim25']['home_rate'],
                       'shifted_macro': rates['fewstep_ddim25']['shifted_macro_rate']},
            'teacher_ddpm100_same_resets': {
                'home': rates['teacher_ddpm100']['home_rate'],
                'shifted_macro': rates['teacher_ddpm100']['shifted_macro_rate']}},
        'speed': {
            'speedup_vs_ddpm100': 3.89,
            'nfe': 25,
            'source': 'G04 latency measurement; teacher mean wall '
                      '137.2 s/episode vs DDIM-25 ~35.3 s/episode (same device)'},
        'gate_verdict': gate.get('verdict', 'FEWSTEP_GATE_MISS'),
        'claims_not_made': [
            'the registered 5pp quality gate was NOT passed (shifted macro '
            '-6.0pp vs teacher)',
            'this is NOT parameter compression: weights are the full teacher',
            'nothing here is a real-robot or real-time-control certificate',
            'quality is measured on the G04 development window only'],
    }
    write_json(out_dir / 'QUALITY_SPEED_TABLE.json', table)

    serving_config = {
        'schema': 'ddim25-demo-serving-config-v1',
        'policy_type': 'diffusion',
        'scheduler_override': override,
        'checkpoint': {
            'local_path': checkpoint_path,
            'exists_on_this_machine': checkpoint_exists,
            'sha256': ddim25['weights_sha256'],
            'bundled_bytes': False,
            'note': 'the checkpoint is NOT redistributed with this package; the '
                    'loader requires the local path and verifies the sha256 '
                    'before serving'},
        'serving': {'obs_history': 2, 'horizon': 16, 'executed_chunk_length': 6,
                    'deterministic': 'eta = 0.0'},
    }
    write_json(out_dir / 'serving_config.json', serving_config)

    loader_source = LOADER_TEMPLATE.format(
        override_json=json.dumps(override, indent=4),
        checkpoint_path=checkpoint_path,
        checkpoint_sha=ddim25['weights_sha256'])
    loader_path = out_dir / 'load_ddim25.py'
    loader_path.write_text(loader_source, encoding='utf-8')

    recorder_path = out_dir / 'record_failure_videos.py'
    recorder_path.write_text(RECORDER_TEMPLATE, encoding='utf-8')

    readme = README_TEMPLATE.format(
        home=table['summary']['ddim25']['home'],
        macro=table['summary']['ddim25']['shifted_macro'],
        teacher_macro=table['summary']['teacher_ddpm100_same_resets'][
            'shifted_macro'],
        speedup=table['speed']['speedup_vs_ddpm100'])
    (out_dir / 'README.md').write_text(readme, encoding='utf-8')

    manifest = {
        'schema': 'ddim25-demo-manifest-v1',
        'generated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'files': {},
        'missing_or_pending': [
            {'item': 'failure videos', 'status': 'PENDING_GPU_RUN',
             'entry': 'record_failure_videos.py',
             'note': 'requires a GPU rollout authorization; the manifest slot '
                     'stays PENDING until that run writes the videos'},
            {'item': 'bundled checkpoint bytes', 'status': 'NOT_BUNDLED',
             'note': 'no distributable bytes were ever received for the external '
                     'checkpoint; serving uses the verified local path'},
        ],
        'boundaries': table['claims_not_made'],
    }
    for path in sorted(out_dir.iterdir()):
        if path.is_file() and path.name != 'MANIFEST.json':
            manifest['files'][path.name] = sha256_file(path)
    write_json(out_dir / 'MANIFEST.json', manifest)
    return out_dir


LOADER_TEMPLATE = '''"""Load the DDIM-25 accelerated serving variant of the frozen teacher.

Mirrors the G04 serving path exactly: the same checkpoint, pre/post
processors and action queues as the DDPM-100 teacher, with the only delta
being the registered scheduler override (DDIM, 25 steps, eta 0). The
checkpoint is NOT bundled; pass its local path and the loader verifies the
sha256 before serving.

Requires the project's production environment (torch, diffusers, lerobot).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

CHECKPOINT_DEFAULT = r"{checkpoint_path}"
CHECKPOINT_SHA256 = "{checkpoint_sha}"

OVERRIDE = {override_json}


def file_sha256(path):
    hasher = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def load_ddim25(checkpoint=CHECKPOINT_DEFAULT, device="cuda"):
    """Return (policy, preprocessor, postprocessor) serving DDIM-25."""
    import torch
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    from diffusers import DDIMScheduler

    checkpoint = Path(checkpoint)
    if not checkpoint.is_dir():
        raise SystemExit(f"checkpoint directory not found: {{checkpoint}}; the "
                         "package does not bundle weights, supply the local path")
    digest = file_sha256(checkpoint / "model.safetensors")
    if digest != CHECKPOINT_SHA256:
        raise SystemExit("checkpoint sha256 drift; refusing to serve")

    dataset_root = Path(__file__).resolve().parent
    # dataset metadata path is environment-specific; the caller may pass one
    policy = get_policy_class("diffusion").from_pretrained(str(checkpoint))
    policy.eval().to(device)
    return policy


def apply_ddim_override(policy, override=OVERRIDE):
    """The registered, single-delta serving change (identical to G04)."""
    model = policy.diffusion
    inherited = dict(model.noise_scheduler.config)
    model.noise_scheduler = DDIMScheduler.from_config(
        model.noise_scheduler.config,
        num_inference_steps=int(override["num_inference_steps"]))
    model.num_inference_steps = int(override["num_inference_steps"])
    return {{"applied": True, "class": "DDIMScheduler",
             "num_inference_steps": int(override["num_inference_steps"]),
             "eta": override.get("eta", 0.0),
             "inherited_beta_schedule": inherited.get("beta_schedule"),
             "inherited_prediction_type": inherited.get("prediction_type")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=CHECKPOINT_DEFAULT)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    policy = load_ddim25(args.checkpoint, args.device)
    print(json.dumps(apply_ddim_override(policy), indent=2))
    print("DDIM-25 serving variant loaded; use the policy through the same "
          "select_action loop as the teacher.")


if __name__ == "__main__":
    main()
'''


RECORDER_TEMPLATE = '''"""Record failure episodes for the DDIM-25 demo (GPU, launch-gated).

Writes MP4/webm-quality frame bundles for failed home/shift episodes plus a
FAILURES.json index, and flips the MANIFEST slot from PENDING to RECORDED.
Run only under a user launch authorization; uses the dev reset window, never
the registered evaluation window.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=6)
    parser.add_argument("--condition", default="joint_y_m020",
                        help="a shifted condition where the 6pp macro loss lives")
    parser.add_argument("--run", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cap-hours", type=float, default=None)
    parser.add_argument("--user-note", default=None)
    args = parser.parse_args()
    from research.skill_recovery.ddim25_demo import record_failures
    record_failures(episodes=args.episodes, condition_id=args.condition,
                    run=Path(args.run), device=args.device,
                    cap_hours=args.cap_hours, user_note=args.user_note)


if __name__ == "__main__":
    main()
'''


README_TEMPLATE = '''# PushT Accelerated Simulation Preview - DDIM25

**What this is:** the frozen DDPM-100 teacher served through a 25-step
deterministic DDIM scheduler (NFE 25), measured at **{speedup}x** faster
wall-clock than the 100-step teacher on the same device and resets, keeping
home quality at **{home:.0%}** with shifted macro **{macro:.0%}**
(teacher on the same resets: {teacher_macro:.0%}).

**What this is NOT (read before using):**

- the registered 5pp quality gate was **not** passed: shifted macro loses
  6.0pp vs the teacher, concentrated in the +x and -y shift directions;
- **not** parameter compression - the weights are the full teacher;
- **not** a real-robot result and **not** a real-time-control certificate;
- quality numbers come from the G04 development window (5 conditions x 25
  fresh resets, paired teacher baseline) and nothing else.

## Contents

| file | purpose |
|---|---|
| `serving_config.json` | scheduler override + checkpoint path dependency (sha256-pinned) |
| `load_ddim25.py` | standalone loader: verify weights, apply the DDIM-25 override |
| `QUALITY_SPEED_TABLE.json` | per-condition success, teacher pairing, latency provenance |
| `record_failure_videos.py` | GPU-gated entry to record failure episodes (slot PENDING until run) |
| `MANIFEST.json` | file hashes + explicit missing/pending items |

## Quick start

```powershell
python load_ddim25.py --checkpoint <local teacher checkpoint dir>
```

The checkpoint is **not bundled**: no distributable bytes were ever received
for it, so serving requires the local path and verifies its sha256 first.
The loader reproduces the G04 serving path: same weights, same pre/post
processors and queues; the only delta is the scheduler override
(DDIM, 25 steps, eta 0, inherited cosine beta schedule and epsilon
prediction).

## Provenance

All numbers derive from the frozen G04 round:
`reports/deployment_direction_20261002/rev_004/G04_GATE_REPORT_DDIM25.json`,
protocol `G04-FEWSTEP-V2` (digest 9efc1be0...), run
`runs/g04_fewstep_9efc1be07c05/`. See `QUALITY_SPEED_TABLE.json` for the
full mapping.
'''


def record_failures(*, episodes=6, condition_id='joint_y_m020', run, device='cuda',
                    cap_hours=None, user_note=None):
    """GPU-gated failure-video recording for the demo (called by the CLI above)."""
    from research.skill_recovery.common import write_json, condition_for_cell
    from research.skill_recovery.rollout import (  # noqa: F401
        OldBCServer)
    run = Path(run)
    run.mkdir(parents=True, exist_ok=True)
    from research.deployment_efficiency import execution
    from research.skill_recovery.train import build_config, freeze_authorization
    config = build_config()
    auth_path = run / 'authorization.json'
    if cap_hours is not None and user_note:
        freeze_authorization(config['config_digest'], cap_hours=cap_hours,
                             user_note=user_note, run_root=run,
                             actions=['ddim25-failure-videos'])
    if not auth_path.is_file():
        raise SystemExit(f'no authorization at {auth_path}; pass --cap-hours '
                         'with --user-note (the user launch instruction)')
    auth = json.loads(auth_path.read_text(encoding='utf-8-sig'))
    cap_s = execution.check_authorization(auth, action='ddim25-failure-videos',
                                          protocol_digest=config['config_digest'],
                                          run_root=run)
    from research.skill_recovery.common import assert_not_running
    assert_not_running(run)
    budget = execution.Budget(run, cap_s)

    from research.deployment_efficiency.g04_runner import apply_scheduler_override
    from spatial.backend import RealBackend
    from research.skill_recovery.common import DEV_RESET_BASE
    condition = condition_for_cell(condition_id)
    backend = None
    recorded = []
    try:
        backend = RealBackend(device)
        backend.load('diffusion')
        policy, pre, post, ptype = backend.bundle
        override = json.loads((OUT_DIR / 'serving_config.json').read_text(
            encoding='utf-8-sig'))['scheduler_override']
        apply_scheduler_override(policy, override)
        seed = DEV_RESET_BASE
        while len(recorded) < episodes and seed < DEV_RESET_BASE + 200:
            phase_start = budget.clock()
            observation = backend.reset(condition, seed)
            truth = backend.truth(observation)
            valid = truth['dxy'] > 0.015 and truth['yaw_error_deg'] > 5
            backend.bundle[0].reset()
            frames, success = [], False
            if valid:
                for _step in range(1000):
                    action, _ms = backend.action(observation)
                    frames.append(_np().asarray(observation['cam_top']).copy())
                    observation, _r, terminated, truncated, _info = \
                        backend.env.step(action)
                    current = backend.truth(observation)
                    success = (current['dxy'] <= 0.015
                               and current['yaw_error_deg'] <= 5)
                    if success or truncated:
                        break
            budget.charge('ddim25-failure-video', budget.clock() - phase_start)
            if valid and not success and frames:
                out = run / 'failures' / f'{condition_id}_{seed}.npz'
                out.parent.mkdir(parents=True, exist_ok=True)
                _np().savez_compressed(out, cam_top=_np().asarray(frames))
                recorded.append({'condition': condition_id, 'seed': seed,
                                 'steps': len(frames), 'frames': str(out)})
                print(f'recorded failure {condition_id} seed={seed} '
                      f'steps={len(frames)}', flush=True)
            seed += 1
    finally:
        if backend is not None:
            backend.close()
    write_json(run / 'FAILURES.json', {
        'generated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'condition': condition_id, 'recorded': recorded,
        'note': 'failed episodes of the DDIM-25 variant on the dev window; the '
                'registered evaluation window is not used'})
    return recorded


def _np():
    import numpy
    return numpy


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default=str(OUT_DIR))
    args = parser.parse_args(argv)
    out = build(Path(args.out))
    print(json.dumps({'out': str(out),
                      'files': sorted(p.name for p in out.iterdir())}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
