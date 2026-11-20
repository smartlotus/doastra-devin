"""Project-local trainer adapter for the L1 visual-shift intervention.

This is the thin layer that binds the frozen operator in `visual_shift.py` to the existing
`spatial.student_train` recipe. It changes no optimizer, schedule, sample stream or normalization,
and it never runs a training step by itself: `train_job` and the prefix path both call the
registered trainer entry point, so the control and the treatment share one code path.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT)]

from research.generalization import visual_shift as vs  # noqa: E402
from research.generalization.contracts import digest, read_json  # noqa: E402

TRAINING_IDS_SOURCE = 'runs/n9_spatial_response_5703c375964a/TRAINING_SUPPORT_AUDIT.json'
BUNDLE_PATH = 'runs/student_campaign_20260910_095428_89133ce2/prepare/bundle.json'
FINAL_STEP = 5000
MICROBATCH = 4
ACCUMULATE = 4
PREFIX_STEP = 100
# The pilot's own hours-per-job cap; the global 24 active-hour cap is enforced by the pilot module.
JOB_HOURS = 8.0


class TorchVisualShift(vs.VisualShift):
    """The frozen transform applied to CUDA float tensors, using the pure offsets for identity.

    The offset decisions and the private RNG live in the pure module, so the identity and the
    checkpointed state are identical to what the CPU tests exercise. Only the array arithmetic is
    performed on device, with the same replicate-pad and crop-origin convention.
    """

    def apply_batch(self, images_by_camera):
        import torch
        keys = list(images_by_camera)
        if set(keys) != set(vs.CAMERAS):
            raise ValueError('both cameras must be present')
        count = images_by_camera[vs.CAMERAS[0]].shape[0]
        if images_by_camera[vs.CAMERAS[1]].shape[0] != count:
            raise ValueError('camera batch sizes differ')
        drawn = self.offsets(count)
        result = {}
        for camera, offsets in (('cam_top', drawn['cam_top']), ('cam_side', drawn['cam_side'])):
            images = images_by_camera[camera]
            if images.dtype != torch.float32 or images.shape[-2:] != vs.IMAGE_HW:
                raise ValueError('the frozen transform expects float32 224x224 images')
            pad = vs.PAD_PIXELS
            # Pad the two spatial dimensions: 4 values for [B,C,H,W], 6 for [B,T,C,H,W] (the
            # trailing pair is a no-op there).
            pad_width = (pad, pad, pad, pad) if images.ndim == 4 else (pad, pad, pad, pad, 0, 0)
            padded = torch.nn.functional.pad(images, pad_width, mode='replicate')
            # Start from the originals and overwrite only the enabled examples: a disabled example
            # keeps its own image bitwise, and a mixed batch stacks nothing.
            out = images.clone()
            for index, (dy, dx) in offsets.items():
                out[index] = padded[index][..., pad + dy:pad + dy + 224, pad + dx:pad + dx + 224]
            result[camera] = out
        return result


def build_augmentation(protocol_digest, arm, optimizer_seed):
    """Deterministically derive the treatment's private augmentation RNG for one job."""
    seed = vs.augmentation_seed('l1-visual-shift-augmentation', protocol_digest, arm, optimizer_seed)
    return TorchVisualShift(vs.AugmentationRNG(seed, label=f'{arm}-seed{optimizer_seed}'))


def control_augmentation():
    """The control arm never receives an augmentation object, not even a disabled one."""
    return None


def training_recipe(optimizer_seed):
    """The bound 5000-update recipe with one per-job optimizer seed substituted."""
    from spatial.student_train import train_spec, validate_train_spec
    recipe = train_spec()
    recipe['seed'] = int(optimizer_seed)
    validate_train_spec(recipe)
    return recipe


def final_checkpoint(run):
    """Scientific final checkpoint: step_005000, never the terminal validation-best pointer."""
    from pathlib import PurePosixPath  # noqa: F401
    return Path(run) / 'checkpoints' / f'step_{FINAL_STEP:06d}'


def train_job(cfg, arm, optimizer_seed, run_path, prefix_only=False):
    """Invoke the registered trainer for one arm/seed job. Returns the trainer receipt.

    `prefix_only` runs the charged timing prefix: it checkpoints with complete resume state at
    update 100 (inside the job's own 5000 updates, schedule and denominator untouched), runs the
    in-situ resume-equivalence probe with the augmentation, then pauses. The receipt records
    status PREFIX_PAUSED and the same run resumes toward step_005000 later.
    """
    from spatial.core import ROOT as SPATIAL_ROOT, inside, write_json
    from spatial.runtime import Paused
    from spatial.student_train import train
    from research.generalization.visual_shift_pilot import protocol_digest, require_launch_authorization
    require_launch_authorization('training a visual-shift pilot job')
    ids = list(cfg['data']['training_ids'])
    recipe = training_recipe(optimizer_seed)
    digest = protocol_digest(cfg)
    augmentation = build_augmentation(digest, arm, optimizer_seed) if arm == 'T' \
        else control_augmentation()
    run = inside(SPATIAL_ROOT, run_path)
    prefix_state = Path(run) / 'prefix_state.json'
    try:
        result = train(run=run, bundle=str(inside(SPATIAL_ROOT, BUNDLE_PATH)), ids=ids, c=recipe,
                       drill=prefix_only, validation_cells=['home'], augmentation=augmentation,
                       prefix_checkpoint=PREFIX_STEP if prefix_only else None,
                       pause_at_prefix=prefix_only)
        status = result.get('status')
    except Paused as exc:
        if not (prefix_only and prefix_state.is_file()):
            raise
        result = {'status': 'PAUSED', 'reason': str(exc)}
        status = 'PREFIX_PAUSED'
    if prefix_only:
        if not prefix_state.is_file():
            raise RuntimeError('a prefix run must record prefix_state.json')
        from spatial.core import read_json
        prefix = read_json(prefix_state)
        if prefix.get('step') != PREFIX_STEP or prefix.get('total_updates') != FINAL_STEP:
            raise RuntimeError('the prefix receipt must record step 100 inside a 5000-update schedule')
    receipt = {'schema': 'l1-visual-shift-training-receipt-v1', 'protocol': vs.PROTOCOL,
               'arm': arm, 'optimizer_seed': optimizer_seed, 'run': str(run),
               'recipe': recipe, 'augmentation': augmentation.identity() if augmentation else None,
               'scientific_checkpoint': str(final_checkpoint(run)),
               'prefix_only': bool(prefix_only), 'status': status, 'trainer_result': result,
               'execution_enabled': False}
    write_json(Path(run) / 'visual_shift_receipt.json', receipt, overwrite=True)
    return receipt


def prefix_forecast(cfg, arm, optimizer_seed, run_path):
    """Read a charged 100-update prefix and project the full 5000-update job.

    The prefix is part of its own 5000 updates, so its elapsed time is subtracted rather than
    added, and the projection is a measured ratio, not a hardware model.
    """
    prefix = read_json(Path(run_path) / 'prefix_state.json')
    if prefix.get('step') != PREFIX_STEP:
        raise ValueError('a prefix receipt must record exactly the 100th update')
    if prefix.get('total_updates') != FINAL_STEP:
        raise ValueError('the prefix must keep the full 5000-update schedule')
    elapsed = float(prefix['elapsed'])
    seconds_per_update = elapsed / PREFIX_STEP
    checkpoint_overhead = cfg['timing']['checkpoint_overhead_seconds']
    milestones = FINAL_STEP // 1000
    projection = seconds_per_update * FINAL_STEP + milestones * checkpoint_overhead
    return {'schema': 'l1-visual-shift-prefix-forecast-v1', 'arm': arm,
            'optimizer_seed': optimizer_seed, 'prefix_step': PREFIX_STEP,
            'prefix_elapsed_seconds': elapsed, 'seconds_per_update': seconds_per_update,
            'projected_training_seconds': projection, 'milestone_checkpoints': milestones,
            'checkpoint_overhead_seconds': checkpoint_overhead,
            'basis': 'measured prefix ratio inside the same 5000-update schedule; no extrapolation '
                     'from older d24-lineage receipts',
            'evidence_of_cue_erasure': 'not assessed from a 100-update prefix'}


def evaluation_identity(cfg, arm, optimizer_seed, condition_id, reset_seed, checkpoint_hash):
    from research.generalization.visual_shift_pilot import protocol_digest
    return digest([vs.PROTOCOL, protocol_digest(cfg), arm, optimizer_seed, condition_id,
                   reset_seed, checkpoint_hash])
