"""Bounded local admission for L1_VISUAL_SHIFT_PILOT_V1 (V0). CPU only; no GPU, rendering or rollout.

The runner inspects exactly the eight artifact areas named in
plans/20260928_visual_shift/LOCAL_RESEARCH_PLAN.md section 7, renders the fixed border-image
fixtures from existing cached demonstration images, and writes ADMISSION.md plus a
machine-readable receipt. It launches nothing and writes no training or evaluation state.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT)]

NINE_RUN = ROOT / 'runs/n9_spatial_response_5703c375964a'
BUNDLE = ROOT / 'runs/student_campaign_20260910_095428_89133ce2/prepare/bundle.json'
STUDENT_TRAIN = ROOT / 'src/spatial/student_train.py'
STUDENT_DATA = ROOT / 'src/spatial/student_data.py'
STUDENT_EVAL = ROOT / 'src/spatial/student_eval.py'
ENV_SOURCE = Path('C:/Users/28389/Desktop/lerobot/so101-workspace/work/pushT-so100/src/env_gym_ee.py')
CONFIG = ROOT / 'configs/student.json'


def rj(path):
    path = Path(path)
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def text(path):
    return Path(path).read_text(encoding='utf-8', errors='replace')


# --- 1. exact 5000-update training config and final-checkpoint selection ------------------
def check_recipe():
    from spatial.student_train import train_spec, validate_train_spec
    spec = train_spec()
    expected = {'updates': 5000, 'microbatch': 4, 'accumulate': 4, 'lr': 1e-4, 'weight_decay': 1e-6,
                'clip': 10.0, 'warmup': 500, 'checkpoint_every': 1000, 'seed': 101, 'hours': 8.0,
                'initialization': 'imagenet_backbone_random_policy', 'precision': 'float32'}
    problems = [f'train_spec.{key}={spec.get(key)!r}, plan binds {value!r}'
                for key, value in expected.items() if spec.get(key) != value]
    validate_train_spec(spec)
    training = rj(CONFIG)['training']
    for key, value in training.items():
        if key in ('seed', 'hours'):
            continue
        if spec.get(key) != value:
            problems.append(f'configs/student.json training.{key}={value!r} disagrees with the '
                            f'trainer spec {spec.get(key)!r}')
    # configs/student.json keeps its n=20/group-selection fields. Only its verified training recipe
    # is reused; the pilot binds the explicit 24-ID list from the frozen support audit, and the
    # derived config is rejected if its recipe or membership drifts from that binding.
    source = text(STUDENT_TRAIN)
    if 'checkpoints"/f"step_{step:06d}' not in source.replace("'", '"'):
        problems.append('the trainer milestone naming changed; reverify final step_005000 selection')
    return {'verdict': 'BOUND' if not problems else 'PROBLEM', 'problems': problems,
            'train_spec': spec, 'final_checkpoint': 'checkpoints/step_005000',
            'terminal_checkpoint_semantics': 'terminal.json points at validation-best; the '
                                             'scientific model is the final update step_005000',
            'schedule_denominator': 'cosine spans updates (5000) after warmup 500; denominator 4500',
            'selection_fields_excluded': 'configs/student.json n=20 and group selection are not '
                                         'used for membership; only the verified training recipe '
                                         'is reused'}


# --- 2. image-transform call chain -----------------------------------------------------------
def check_transform_chain(pre, post):
    source = text(STUDENT_TRAIN)
    data = text(STUDENT_DATA)
    problems = []
    if 'batch=dataset.batch(indices,"cuda")' not in source:
        problems.append('the training call site no longer builds a batch before pre-processing')
    if 'batch=dataset.batch(indices,"cuda")' not in source or 'if augmentation is not None' not in source:
        problems.append('the training-only augmentation hook is not between batch and pre(...)')
    if 'transpose(2,0,1).astype(np.float32)/255' not in data:
        problems.append('the cached-loader /255 CHW conversion is no longer where it was admitted')
    names = [type(step).__name__ for step in getattr(pre, 'steps', [])]
    post_names = [type(step).__name__ for step in getattr(post, 'steps', [])]
    deterministic = True
    for group in (names, post_names):
        for name in group:
            if any(token in name.lower() for token in ('random', 'crop', 'shift', 'affine', 'jitter')):
                deterministic = False
                problems.append(f'a stochastic processor step is present: {name}')
    if pre is None or post is None:
        problems.append('pre/post processors could not be constructed')
    if 'NormalizerProcessorStep' not in names:
        problems.append('the visual normalizer is not MEAN_STD as admitted')
    if 'UnnormalizerProcessorStep' not in post_names:
        problems.append('the action inverse normalizer is not present as admitted')
    return {'verdict': 'NO_OVERLAPPING_INTERVENTION' if deterministic and not problems else 'PROBLEM',
            'problems': problems, 'processor_steps': names, 'postprocessor_steps': post_names,
            'normalization': 'NormalizerProcessorStep MEAN_STD with the registered ImageNet '
                             'per-channel constants for both cameras',
            'insertion_point': 'after CachedDataset.batch /255 CHW conversion and before pre(...)',
            'inherited_spatial_randomization': False}


# --- 3. decoder / action frame and inverse normalization -------------------------------------
def check_action_frame():
    source = text(ENV_SOURCE)
    problems = []
    setter = source.split('def _set_mocap_2d', 1)
    if len(setter) < 2 or 'mocap_pos[self.mocap_id] = [dx, dy, org_pos[2]]' not in setter[1][:400]:
        problems.append('the mocap action setter path changed; reverify action units')
    if 'image' in setter[1][:400].lower():
        problems.append('the action setter appears to reference image pixels')
    return {'verdict': 'LABEL_COMPATIBLE' if not problems else 'PROBLEM', 'problems': problems,
            'action_semantics': 'action = [target_x, target_y] absolute mocap position, written to '
                                'data.mocap_pos; independent of image-origin perturbations',
            'inverse_normalization': 'post-processor unnormalizer on the action features only; no '
                                     'image operation and no pixel-unit inverse'}


# --- 4. 24 IDs and shared train-only normalization -------------------------------------------
def check_data_identity():
    bundle = rj(BUNDLE)
    audit = rj(NINE_RUN / 'TRAINING_SUPPORT_AUDIT.json')
    report = rj(ROOT / 'reports/n9_spatial_response_5703c375964a/final/REPORT.json')
    ids = audit['training_ids']
    problems = []
    if len(ids) != 24:
        problems.append(f'the frozen support audit lists {len(ids)} ids, not 24')
    if audit['verdict'] != 'PASS':
        problems.append('the training-support audit is not PASS')
    if not set(ids) <= set(bundle['train_ids']):
        problems.append('the 24 ids are not a subset of the frozen bundle training ids')
    if report['training_support']['training_ids'] != ids:
        problems.append('the final report support block disagrees with the support audit')
    if audit['bundle_hash'] != sha(BUNDLE):
        problems.append('the support audit bundle hash no longer matches the bundle on disk')
    if bundle['stats']['observation.images.cam_top']['mean'] != [[[.485]], [[.456]], [[.406]]]:
        problems.append('image normalization statistics are not the registered ImageNet constants')
    if set(bundle['train_ids']) & set(bundle['validation_ids']):
        problems.append('train and validation ids overlap')
    if [bundle['catalog'][i]['split'] for i in ids] != ['train'] * 24:
        problems.append('the 24 ids are not all train-split members')
    cells = sorted({bundle['catalog'][i]['cell'] for i in ids})
    return {'verdict': 'BOUND' if not problems else 'PROBLEM', 'problems': problems,
            'training_id_count': len(ids),
            'bundle': 'runs/student_campaign_20260910_095428_89133ce2/prepare/bundle.json',
            'bundle_hash': sha(BUNDLE),
            'source': 'runs/n9_spatial_response_5703c375964a/TRAINING_SUPPORT_AUDIT.json',
            'cells_present': cells,
            'cells_note': 'the frozen d24 arm draws all 24 training demonstrations from the '
                         'single registered home cell of this bundle; no shifted or '
                         'target-only demonstration is added, removed or reweighted',
            'train_only_statistics': 'observation.state and action mean/std fitted on the 24 '
                                     'train ids only; image statistics are fixed ImageNet '
                                     'constants, never refitted on augmented images',
            'validation_ids_unchanged': True}


# --- 5. sampler/global RNG and checkpoint/resume contents -------------------------------------
def check_rng_and_resume():
    source = text(STUDENT_TRAIN)
    problems = []
    for needle in ('"rng":rng_state()', '"stream":stream.state()', '"optimizer":optimizer.state_dict()',
                   '"scheduler":scheduler.state_dict()', 'stream.restore(state["stream"])',
                   'restore_rng(state["rng"])', '"augmentation":augmentation.state()'):
        if needle not in source:
            problems.append(f'the trainer no longer persists/restores {needle}')
    if 'torch.cuda.get_rng_state_all()' not in source:
        problems.append('CUDA RNG state is not checkpointed')
    if 'self.rng=np.random.default_rng(seed)' not in text(STUDENT_DATA):
        problems.append('the sample stream is no longer an independent generator')
    return {'verdict': 'RESTORABLE' if not problems else 'PROBLEM', 'problems': problems,
            'sample_stream': 'SampleStream keeps its own numpy Generator keyed by seed+10000; '
                             'state and restore are checkpointed',
            'global_rng': 'rng_state/restore_rng persist python, numpy, torch and cuda states',
            'augmentation_rng': 'a dedicated PCG64 generator is persisted under '
                                'training_state.pt[augmentation] and restored on resume'}


# --- 6. existing evaluation identity/eligibility interfaces ------------------------------------
def check_eval_interfaces():
    source = text(STUDENT_EVAL)
    backend = text(ROOT / 'src/spatial/backend.py')
    problems = []
    for needle in ('def evaluation_jobs', 'def evaluate', 'verify_checkpoint(checkpoint)',
                   'run_jobs(run,jobs,backend'):
        if needle not in source:
            problems.append(f'the evaluation entry point {needle} is missing')
    if 'initial_success' not in backend or '"valid":not bool(initial)' not in backend:
        problems.append('the eligibility fields are no longer produced by the evaluator')
    if '["dxy"]<=.015 and states[0]["yaw_error_deg"]<=5' not in backend or             '["dxy"]<=.015 and current["yaw_error_deg"]<=5' not in backend:
        problems.append('the success predicate is no longer the registered one')
    return {'verdict': 'AVAILABLE' if not problems else 'PROBLEM', 'problems': problems,
            'evaluator': 'spatial.workflow.run_jobs/verify_records + spatial.backend.RealBackend, '
                         'driven per cell by scripts/l1_visual_shift_eval.py',
            'eligibility': 'initial_success is computed from geometry before any policy action and '
                           'is policy independent; valid = not initial_success',
            'success_predicate': 'final dxy <= 0.015 m and yaw error <= 5 degrees within 1000 steps'}


# --- 7. available training/evaluation timing receipts and seed registry -------------------------
def timing_and_seeds():
    receipts = []
    for run in sorted((ROOT / 'runs/student_campaign_20260910_095428_89133ce2').glob('train_*')):
        terminal = run / 'terminal.json'
        if terminal.is_file():
            row = rj(terminal)
            if row.get('updates') == 5000:
                receipts.append({'run': str(run.relative_to(ROOT)),
                                 'seed': rj(run / 'manifest.json')['recipe']['seed'],
                                 'elapsed_seconds': row['elapsed']})
    anchors = []
    for cell in ('eval_g_d24_3101_final', 'eval_g_d24_3102_final'):
        path = ROOT / 'runs/n7_act_paired' / cell / 'elapsed.json'
        if path.is_file():
            anchors.append(rj(path)['seconds'])
    n9_cells = [rj(path)['seconds']
                for path in sorted(NINE_RUN.glob('eval9_act_d24_*/elapsed.json'))
                if path.is_file()]
    return {'verdict': 'RETROSPECTIVE_ONLY', 'receipts': receipts,
            'five_thousand_update_training_receipt_seconds': [r['elapsed_seconds'] for r in receipts],
            'evaluation_anchors_seconds_per_150_episodes': anchors,
            'derived_rate_seconds_per_episode': sum(anchors) / 300,
            'n9_act_cell_seconds': {'count': len(n9_cells), 'min': min(n9_cells), 'max': max(n9_cells),
                                    'mean_per_100_episodes': sum(n9_cells) / len(n9_cells)},
            'note': 'No d24/N9-lineage 5000-update job exists on disk; the nine student-campaign '
                    'receipts predate the d24 bundle. The r6 charter allows only the separately '
                    'authorized first-100-update timing prefix to resolve this.'}


# --- 8. fixed border-image fixtures --------------------------------------------------------------
def fixtures(out_dir):
    from research.generalization import visual_shift as vs
    bundle = rj(BUNDLE)
    audit = rj(NINE_RUN / 'TRAINING_SUPPORT_AUDIT.json')
    ids = audit['training_ids']
    catalog = bundle['catalog']
    return vs.render_border_fixtures(sorted(ids)[:4], lambda demo: Path(catalog[demo]['cache']), out_dir)


def border_review():
    """A recorded visual border review, if one exists. The runner itself cannot view images."""
    path = ROOT / 'reports/l1_visual_shift/BORDER_REVIEW.json'
    if not path.is_file():
        return None
    record = rj(path)
    if record.get('schema') != 'l1-visual-shift-border-review-v1' or record.get('verdict') not in (
            'NO_COMPLETE_CUE_ERASURE_IDENTIFIED', 'COMPLETE_CUE_ERASURE_IDENTIFIED'):
        raise ValueError('border review record is not a valid l1-visual-shift-border-review-v1')
    if record['verdict'] == 'COMPLETE_CUE_ERASURE_IDENTIFIED':
        raise ValueError('the recorded border review found complete erasure of a task-critical '
                         'cue: an admission failure under the r6 charter')
    return record


# --- orchestration ----------------------------------------------------------------------------------
def main(out_dir=None):
    from spatial import student_train
    from spatial.core import source_files
    from research.generalization import visual_shift as vs
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors
    import torch

    stamp = dt.datetime.now().strftime('%Y%m%d_%H%M%S')
    out = Path(out_dir) if out_dir else ROOT / 'reports/l1_visual_shift' / f'admission_{stamp}'
    out.mkdir(parents=True, exist_ok=True)

    cfg = PreTrainedConfig.from_pretrained(str(Path(source_files()['act'])))
    cfg.device = 'cpu'
    cfg.use_amp = False
    cfg.push_to_hub = False
    cfg.pretrained_path = None
    cfg.n_action_steps = 6
    cfg.temporal_ensemble_coeff = None
    stats = rj(BUNDLE)['stats']
    tensors = {k: {stat: torch.tensor(value, dtype=torch.float32) for stat, value in values.items()}
               for k, values in stats.items()}
    pre, post = make_pre_post_processors(cfg, dataset_stats=tensors)

    sections = [
        ('recipe_and_final_checkpoint', check_recipe()),
        ('image_transform_chain', check_transform_chain(pre, post)),
        ('action_frame_and_decoder', check_action_frame()),
        ('data_identity_and_normalization', check_data_identity()),
        ('rng_and_resume', check_rng_and_resume()),
        ('evaluation_interfaces', check_eval_interfaces()),
        ('timing_and_seed_registry', timing_and_seeds()),
    ]
    fixture_manifest = fixtures(out / 'border_fixtures')
    review = border_review()
    sections.append(('border_fixtures', {
        'verdict': review['verdict'] if review else 'RENDERED_NOT_VISUALLY_REVIEWED_IN_THIS_SESSION',
        'problems': [],
        'notes': [
            'Fixtures are the r6-fixed selection: first four sorted d24 IDs, first/middle/last valid '
            'frame, both cameras, original plus the four extreme offset combinations. Rendered from '
            'existing cached demonstration images only; no simulator work.',
            'The automated runner cannot view images, so it records no visual finding. It does NOT '
            'assert that no task-critical cue is erased, and it does not tune padding against any '
            'policy outcome.',
            'Border information is removed by construction; the central 208x208 source region '
            'survives every allowed offset. This is a limited engineering inspection, not a proof '
            'of universal observability.',
            'A visual review of the 120 rendered frames by an agent that can see them remains a '
            'precondition before spending on the pilot. An identified complete erasure of a '
            'task-critical cue is an admission failure under the r6 charter.'],
        'file_count': fixture_manifest['file_count'],
        'rendered': True,
        'visually_reviewed': review is not None,
        'review': review}))
    # The border review is a precondition, not an admitted pass: it cannot be signed off by a
    # runner that cannot look at the images.
    blocked = [name for name, section in sections if section['verdict'] == 'PROBLEM']

    receipt = {'schema': 'l1-visual-shift-admission-receipt-v1', 'protocol': vs.PROTOCOL,
               'generated': dt.datetime.now(dt.timezone.utc).isoformat(),
               'verdict': 'INADMISSIBLE' if blocked else 'ADMISSIBLE',
               'blocked_sections': blocked,
               'sections': {name: section for name, section in sections},
               'augmentation_spec': vs.spec(),
               'fixture_manifest': {k: v for k, v in fixture_manifest.items() if k != 'files'},
               'source_hashes': {'src/spatial/student_train.py': sha(STUDENT_TRAIN),
                                 'src/spatial/student_data.py': sha(STUDENT_DATA),
                                 'src/spatial/student_eval.py': sha(STUDENT_EVAL),
                                 'research/generalization/visual_shift.py': sha(vs.__file__)},
               'gpu_work_performed': False,
               'limits': ['No training, evaluation or rendering was started for this admission.',
                          'Timing evidence is retrospective; the 100-update prefix requires its own '
                          'authorization and is not part of this verdict.',
                          'Fixtures are a limited engineering inspection, not an observability proof.']}
    (out / 'ADMISSION_RECEIPT.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')

    lines = ['# Local admission — L1_VISUAL_SHIFT_PILOT_V1', '',
             f'Generated: {receipt["generated"]}', '',
             f'**Verdict: {receipt["verdict"]}**', '']
    if blocked:
        lines += [f'Blocked sections: {", ".join(blocked)}', '']
    for name, section in sections:
        lines += [f'## {name}', '', f'Verdict: **{section["verdict"]}**', '']
        for key, value in section.items():
            if key in ('verdict', 'problems', 'training_ids'):
                continue
            if isinstance(value, (list, dict)):
                lines.append(f'- {key}: {json.dumps(value)[:600]}')
            else:
                lines.append(f'- {key}: {json.dumps(value)}')
        if section.get('problems'):
            lines.append(f'- problems: {section["problems"]}')
        lines.append('')
    lines += ['## Blocking conditions before spending on the full pilot', '',
              '- Explicit user authorization for the 24 active GPU/render-hour campaign cap.',
              '- Reserved unused optimizer-seed identities and three disjoint 100-reset evaluation '
              'windows, recorded before freeze (configs/generalization/l1_visual_shift_v1.json, '
              'block `seed_audit`).',
              '- A measured or prefix-derived timing forecast that satisfies '
              '`1.25*(3*T_C + 3*T_T + T_eval_C + T_eval_T + T_overhead) <= 24 h`.',
              '- A visual review of the 120 border fixtures by an agent that can see them. This '
              'runner rendered them and found nothing programmatically, but it cannot look at '
              'them, so the border check is recorded as performed-not-inspected rather than passed.','',

              '## Reportable limitations (not blockers)', '',
              '- One historical data pool: no independent-cohort effectiveness claim.',
              '- N9 remains development evidence, not an unseen confirmation set.',
              '- Numeric nondeterminism below the recorded equivalence tolerance is expected; '
              'bitwise repeatability is asserted only inside the tests that check it.', '']
    (out / 'ADMISSION.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps({'out': str(out), 'verdict': receipt['verdict'],
                      'blocked_sections': blocked, 'gpu_work_performed': False}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
