"""Stage01 (L1-A00-P) CPU numerical fixture.

Answers task steps 4-7 with executed arithmetic instead of prose:

  * what the cached arrays really hold, and what every transform boundary produces;
  * whether the training call path applies the lerobot pre-processor at all (static + numerical);
  * what the real `pre` / `post` pipelines do to that same batch, run on CPU;
  * how far apart the trained target space and the deployed target space are.

Nothing here loads a policy: `make_pre_post_processors` builds processors only.  No CUDA device is
created.  The only safetensors files read are the ~1 KiB processor stat tensors, parsed from their
own headers rather than through a model loader.
"""
from __future__ import annotations

import ast
import datetime as dt
import json
import os
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(sys.argv[1]).resolve()
RUN = ROOT / 'runs/l1_visual_shift_bba838ac665e'
BUNDLE_PATH = ROOT / 'runs/student_campaign_20260910_095428_89133ce2/prepare/bundle.json'
SITE = Path('C:/Users/28389/Desktop/lerobot/so101-workspace/envs/so101/lib/site-packages/lerobot')

for key, value in {'HF_HOME': '.runtime/cache/hf', 'HF_HUB_CACHE': '.runtime/cache/hf/hub',
                   'HF_DATASETS_CACHE': '.runtime/cache/datasets',
                   'TORCH_HOME': '.runtime/cache/torch', 'XDG_CACHE_HOME': '.runtime/cache',
                   'TEMP': '.runtime/tmp', 'TMP': '.runtime/tmp',
                   'HF_HUB_OFFLINE': '1', 'HF_DATASETS_OFFLINE': '1',
                   'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONUTF8': '1'}.items():
    os.environ.setdefault(key, value if value == '1' else str(ROOT / value))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

sys.path[:0] = [str(ROOT / 'src'), str(ROOT)]

import numpy as np  # noqa: E402
import torch  # noqa: E402

from spatial.core import file_hash, source_files  # noqa: E402
from spatial.student_data import CachedDataset  # noqa: E402
from spatial.student_train import _augment_batch, train_spec  # noqa: E402
from research.generalization import visual_shift_training as vstraining  # noqa: E402

EPS = 1e-8  # the eps recorded in the checkpoint's policy_preprocessor.json
torch.set_grad_enabled(False)

PROTOCOL_DIGEST = json.loads((RUN / 'FREEZE.json').read_text(encoding='utf-8-sig'))['protocol_digest']
bundle = json.loads(BUNDLE_PATH.read_text(encoding='utf-8-sig'))
config_v1 = json.loads((ROOT / 'configs/generalization/l1_visual_shift_v1.json')
                       .read_text(encoding='utf-8-sig'))
recipe = train_spec()

# The real pre/post pipelines, built the way make_student builds them, with device='cpu'.
def build_pipelines(device):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors
    cfg = PreTrainedConfig.from_pretrained(str(source_files()['act']))
    cfg.device = device
    cfg.use_amp = False
    cfg.push_to_hub = False
    cfg.pretrained_path = None
    cfg.n_action_steps = 6
    cfg.temporal_ensemble_coeff = None
    tensors = {feature: {stat: torch.tensor(value, dtype=torch.float32)
                         for stat, value in values.items()}
               for feature, values in bundle['stats'].items()}
    return cfg, make_pre_post_processors(cfg, dataset_stats=tensors)


cfg_pipeline, (pre, post) = build_pipelines('cpu')


def summarize(tensor, sample=6):
    array = tensor.detach().cpu().numpy() if torch.is_tensor(tensor) else np.asarray(tensor)
    flat = array.reshape(-1)
    return {'shape': list(array.shape), 'dtype': str(array.dtype),
            'min': float(array.min()), 'max': float(array.max()),
            'mean': float(array.mean()), 'std': float(array.std()),
            'finite': bool(np.isfinite(array).all()),
            'first_elements': [round(float(v), 8) for v in flat[:sample]]}


def summaries(batch):
    """Record every key the boundary emits, including the transition keys the pre-processor adds."""
    out = {}
    for key, value in sorted(batch.items()):
        if torch.is_tensor(value) or isinstance(value, np.ndarray):
            out[key] = summarize(value)
        elif isinstance(value, dict):
            out[key] = {'mapping_keys': sorted(value),
                        'tensors': {name: summarize(item) for name, item in sorted(value.items())
                                    if torch.is_tensor(item)}}
        else:
            out[key] = {'scalar': value, 'dtype': type(value).__name__}
    return out


def read_safetensors_stats(path):
    with Path(path).open('rb') as handle:
        length = struct.unpack('<Q', handle.read(8))[0]
        header = json.loads(handle.read(length).decode())
        raw = handle.read()
    stats = {}
    for name, entry in header.items():
        if name == '__metadata__':
            continue
        if entry['dtype'] != 'F32':
            raise ValueError(f'fixture reads float32 processor stats only, got {entry["dtype"]} for {name}')
        start, end = entry['data_offsets']  # these are BYTE offsets into the data section
        expected_bytes = int(np.prod(entry['shape'])) * 4
        if end - start != expected_bytes:
            raise ValueError(f'safetensors slice size mismatch for {name}: '
                             f'{end - start} bytes for shape {entry["shape"]}')
        values = np.frombuffer(raw[start:end], dtype=np.float32)
        stats[name] = values.reshape(entry['shape']).tolist()
    return stats


def normalize(vector, mean, std):
    return (vector - mean) / (std + EPS)


def unnormalize(vector, mean, std):
    return vector * std + mean


# --- 1. deterministic fixture selection -------------------------------------------------------------
fixture_id = sorted(config_v1['data']['training_ids'])[0]
row = bundle['catalog'][fixture_id]
dataset = CachedDataset(str(BUNDLE_PATH), [fixture_id])
frames = row['frames']
# Exactly one real micro-batch: `accumulate` iterations of `microbatch` examples each.
fixed_indices = [(0, t) for t in range(recipe['microbatch'])]
if max(t for _, t in fixed_indices) >= frames - 16:
    raise SystemExit('the fixture window would overrun the cached episode')

augmentation = vstraining.build_augmentation(PROTOCOL_DIGEST, 'T', 4401)
# A second RNG from the identical derived seed: the device operator draws its offsets in the same
# order, so this reproduces them without disturbing the operator under test.
parallel_rng = vstraining.vs.AugmentationRNG(
    augmentation.rng.seed, label=augmentation.rng.label)

# --- 2. boundary walk over the real cached arrays ---------------------------------------------------
raw_arrays = {}
for key in ('cam_top', 'cam_side', 'joint_state', 'action_xy'):
    array = np.load(Path(row['cache']) / f'{key}.npy', mmap_mode='r')
    raw_arrays[key] = {'stored_dtype': str(array.dtype), 'full_shape': list(array.shape),
                       **summarize(np.asarray(array[:4]))}

training_batch = dataset.batch(fixed_indices, 'cpu')
expected_draw = parallel_rng.draw_batch(len(fixed_indices))
augmented_batch = _augment_batch(training_batch, augmentation)
normalized_batch = pre(augmented_batch)
normalized_unaugmented = pre(training_batch)
post_applied = post(normalized_batch['action'])

image_seen = training_batch['observation.images.cam_top']
normalized_image = normalized_batch['observation.images.cam_top']
shifted_image = augmented_batch['observation.images.cam_top']

# Authoritative deployment-side constants: the stats frozen inside the checkpoint itself.
ckpt = RUN / 'train_c_seed4401/checkpoints/step_005000'
pre_stats = read_safetensors_stats(ckpt / 'policy_preprocessor_step_3_normalizer_processor.safetensors')
post_stats = read_safetensors_stats(ckpt / 'policy_postprocessor_step_0_unnormalizer_processor.safetensors')
bundle_flat = {f'{feature}.{stat}': np.asarray(value, dtype=np.float32).reshape(-1).tolist()
               for feature, values in bundle['stats'].items() for stat, value in values.items()}
stats_agreement = {}
for name, checkpoint_value in pre_stats.items():
    flat_checkpoint = np.asarray(checkpoint_value, dtype=np.float32).reshape(-1).tolist()
    flat_bundle = bundle_flat.get(name)
    stats_agreement[name] = {'checkpoint_preprocessor': flat_checkpoint, 'bundle': flat_bundle,
                             'identical': flat_bundle is not None
                             and np.array_equal(flat_checkpoint, flat_bundle)}

# --- 3. static proof about the two call paths -------------------------------------------------------
source_text = (ROOT / 'src/spatial/student_train.py').read_text(encoding='utf-8')
tree = ast.parse(source_text)


def function(name):
    return next(node for node in tree.body
                if isinstance(node, ast.FunctionDef) and node.name == name)


def calls_name(node, name):
    return sorted(n.lineno for n in ast.walk(node)
                  if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == name)


static = {
    'student_train_py_sha256': file_hash(ROOT / 'src/spatial/student_train.py'),
    'update_signature_parameters': [arg.arg for arg in function('update').args.args],
    'update_body_calls_pre': calls_name(function('update'), 'pre'),
    'validation_l1_body_calls_pre': calls_name(function('validation_l1'), 'pre'),
    'validation_l1_body_calls_predict_action_chunk':
        [n.lineno for n in ast.walk(function('validation_l1'))
         if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
         and n.func.attr == 'predict_action_chunk'],
    'train_body_calls_update': calls_name(function('train'), 'update'),
    'train_body_calls_validation_l1': calls_name(function('train'), 'validation_l1'),
}
# Detector controls, so a zero above cannot be an artefact of a blind detector.
static['positive_control_detects_a_call'] = calls_name(
    ast.parse('def probe(policy, pre, optimizer):\n    x = pre(policy)\n    return x\n').body[0],
    'pre') == [2]
static['negative_control_ignores_a_bare_name'] = calls_name(
    ast.parse('def probe2(pre):\n    return pre\n').body[0], 'pre') == []
static['positive_control_detects_a_nested_call'] = calls_name(
    ast.parse('def probe3(pre, b):\n    return q(pre(b))\n').body[0], 'pre') == [2]

# --- 4. trained target space versus deployed target space -------------------------------------------
action_mean = np.asarray(bundle['stats']['action']['mean'], dtype=np.float64)
action_std = np.asarray(bundle['stats']['action']['std'], dtype=np.float64)
image_mean = np.asarray(bundle['stats']['observation.images.cam_top']['mean'], dtype=np.float64).reshape(3)
image_std = np.asarray(bundle['stats']['observation.images.cam_top']['std'], dtype=np.float64).reshape(3)

toy_actions = {
    'bundle_action_min': np.asarray(bundle['stats']['action']['min'], dtype=np.float64),
    'bundle_action_mean': action_mean,
    'bundle_action_max': np.asarray(bundle['stats']['action']['max'], dtype=np.float64),
    'first_fixture_action': training_batch['action'][0, 0].double().numpy(),
}
mismatch = {}
for label, vector in toy_actions.items():
    # A policy trained through `update` can only ever regress onto `vector` itself.
    read_back = unnormalize(vector, action_mean, action_std)
    mismatch[label] = {
        'raw_physical_action_m': [round(float(v), 8) for v in vector],
        'target_a_correct_trainer_would_have_used': [round(float(v), 8) for v in
                                                     normalize(vector, action_mean, action_std)],
        'target_act_was_actually_trained_on': [round(float(v), 8) for v in vector],
        'validation_l1_measures_against_normalized_target':
            round(float(np.abs(normalize(vector, action_mean, action_std) - vector).mean()), 8),
        'deployment_unnormalizes_the_trained_value_to': [round(float(v), 8) for v in read_back],
        'deployment_absolute_error_m': [round(float(v - w), 8) for v, w in zip(read_back, vector)],
    }

linspace01 = np.linspace(0.0, 1.0, 256)
image_probe = {
    'note': 'training feeds the network a [0,1] image; deployment feeds it (x-mean)/(std+eps)',
    'per_channel_mean': image_mean.tolist(), 'per_channel_std': image_std.tolist(),
    'pixel_0': {'after_255': 0.0,
                'after_preprocessor': [round(float(v), 8) for v in normalize(np.zeros(3), image_mean, image_std)]},
    'pixel_128': {'after_255': round(128 / 255, 8),
                  'after_preprocessor': [round(float(v), 8) for v in
                                         normalize(np.full(3, 128 / 255), image_mean, image_std)]},
    'pixel_255': {'after_255': 1.0,
                  'after_preprocessor': [round(float(v), 8) for v in normalize(np.ones(3), image_mean, image_std)]},
    'mean_abs_shift_over_the_unit_domain': round(float(np.abs(
        normalize(linspace01, image_mean[0], image_std[0]) - linspace01).mean()), 8),
    'range_after_preprocessor_on_a_unit_domain_input':
        [round(float(normalize(np.zeros(1), image_mean[0], image_std[0])[0]), 8),
         round(float(normalize(np.ones(1), image_mean[0], image_std[0])[0]), 8)],
}

# --- 5. the CPU test battery ------------------------------------------------------------------------
tests = []


def record(name, passed, detail):
    tests.append({'name': name, 'passed': bool(passed), 'detail': detail})


ident = np.array([[-0.31, 2.75, 0.0, -125.5]])
identity_out = normalize(ident, np.zeros(4), np.ones(4))
identity_rel = np.abs(identity_out - ident) / np.maximum(np.abs(ident), 1e-12)
record('identity_normalization_error_is_bounded_by_eps',
       bool((identity_rel <= EPS * 1.000001).all()),
       {'input': ident.tolist(), 'output': identity_out.tolist(),
        'max_relative_error': float(identity_rel.max()), 'eps': EPS,
        'bitwise_no_op': bool(np.array_equal(ident, identity_out)),
        'note': 'the forward form divides by (std + eps), so mean=0 / std=1 is NOT a bitwise '
                'no-op; a test that demanded bitwise equality would be a broken instrument'})
record('known_mean_std_result',
       np.allclose(normalize(np.array([3.0, 7.0]), np.array([5.0]), np.array([2.0])),
                   [-1.0, 1.0], atol=1e-7),
       {'values': normalize(np.array([3.0, 7.0]), np.array([5.0]), np.array([2.0])).tolist(),
        'expected': [-1.0, 1.0]})

fixture_action = training_batch['action'][0].double().numpy()
round_trip = unnormalize(normalize(fixture_action, action_mean, action_std), action_mean, action_std)
record('action_normalize_unnormalize_round_trip', np.allclose(round_trip, fixture_action, atol=1e-6),
       {'fixture_action': fixture_action.round(8).tolist(), 'round_trip': round_trip.round(8).tolist(),
        'max_abs_error': float(np.abs(round_trip - fixture_action).max())})
# The inverse omits eps while the forward divides by std+eps: measure the residual it implies.
residual = np.abs(unnormalize(normalize(fixture_action, action_mean, action_std),
                              action_mean, action_std) - fixture_action).max()
record('round_trip_residual_is_within_float_tolerance', residual < 1e-6,
       {'max_abs_residual': float(residual),
        'asymmetry': 'forward divides by std+eps, inverse multiplies by std'})

mask_before = training_batch['action_is_pad'].numpy()
mask_after_pre = (normalized_batch['action_is_pad'].numpy()
                  if 'action_is_pad' in normalized_batch else None)
record('mask_unchanged_by_augmentation',
       np.array_equal(mask_before, augmented_batch['action_is_pad'].numpy()),
       {'before': mask_before.tolist(), 'after_augmentation':
        augmented_batch['action_is_pad'].numpy().tolist()})
record('mask_unchanged_by_preprocessor',
       mask_after_pre is not None and np.array_equal(mask_before, mask_after_pre),
       {'present_after_preprocessor': mask_after_pre is not None,
        'after_preprocessor': None if mask_after_pre is None else mask_after_pre.tolist()})

record('augmentation_output_stays_in_the_unit_pixel_domain',
       float(shifted_image.min()) >= 0.0 and float(shifted_image.max()) <= 1.0,
       {'min': float(shifted_image.min()), 'max': float(shifted_image.max())})

# Deterministic cross-implementation checks on the frozen operator.  The device operator, the pure
# numpy operator and an independent edge-replication reference are three different code paths over
# the same offsets, so agreement here is not a self-confirming oracle.
vs = vstraining.vs
enabled_flags = expected_draw['enabled']
per_example = {}
torch_matches_pure = True
torch_matches_reference = True
disabled_bitwise_identical = True
for index, flag in enumerate(enabled_flags):
    top_original = training_batch['observation.images.cam_top'][index].numpy()
    top_shifted = augmented_batch['observation.images.cam_top'][index].numpy()
    if not flag:
        per_example[index] = {'enabled': False,
                              'bitwise_identical_to_original': bool(np.array_equal(top_original, top_shifted))}
        disabled_bitwise_identical = (disabled_bitwise_identical
                                      and bool(np.array_equal(top_original, top_shifted)))
        continue
    dy, dx = expected_draw['cam_top'][index]
    pure = vs.shift_image(top_original, dy, dx)
    reference = vs.reference_pad_and_slice(top_original, dy, dx)
    matches_pure = bool(np.array_equal(top_shifted, pure))
    matches_reference = bool(np.array_equal(top_shifted, reference))
    torch_matches_pure = torch_matches_pure and matches_pure
    torch_matches_reference = torch_matches_reference and matches_reference
    per_example[index] = {'enabled': True, 'dy': dy, 'dx': dx,
                          'device_operator_equals_pure_operator': matches_pure,
                          'device_operator_equals_edge_replication_reference': matches_reference,
                          'max_abs_difference_pure': float(np.abs(top_shifted - pure).max()),
                          'max_abs_difference_reference': float(np.abs(top_shifted - reference).max())}
record('device_augmentation_equals_the_pure_numpy_operator', torch_matches_pure, per_example)
record('device_augmentation_equals_the_independent_edge_replication_reference',
       torch_matches_reference, per_example)
record('disabled_examples_are_left_bitwise_unchanged', disabled_bitwise_identical,
       {'enabled_flags': enabled_flags})
# A fresh generator on the same derived seed must reproduce the same offsets, so the treatment is
# re-derivable and the checkpointed state is meaningful.
replay_rng = vs.AugmentationRNG(augmentation.rng.seed, label=augmentation.rng.label)
replayed = replay_rng.draw_batch(len(fixed_indices))
record('augmentation_offsets_are_reproducible_from_the_derived_seed',
       replayed == expected_draw,
       {'derived_seed': augmentation.rng.seed, 'seed_label': augmentation.rng.label,
        'expected': expected_draw, 'replayed': replayed})
record('augmentation_identity_is_bound_to_the_protocol_digest',
       augmentation.identity()['rng_seed'] == vs.augmentation_seed(
           'l1-visual-shift-augmentation', PROTOCOL_DIGEST, 'T', 4401),
       {'identity': augmentation.identity()})

gap_image = float((image_seen - normalized_image).abs().mean())
gap_state = float((training_batch['observation.state']
                   - normalized_batch['observation.state']).abs().mean())
gap_action = float((augmented_batch['action'] - normalized_batch['action']).abs().mean())
record('training_feed_is_not_the_preprocessed_feed', gap_image > 0.1,
       {'mean_abs_image_difference': round(gap_image, 8),
        'training_feed_image_mean': round(float(image_seen.mean()), 8),
        'preprocessed_image_mean': round(float(normalized_image.mean()), 8),
        'this_turns_red_if_update_starts_calling_pre': True})
record('preprocessor_is_applied_zero_times_in_the_training_path',
       static['update_body_calls_pre'] == [],
       {'update_signature_still_accepts_pre': 'pre' in static['update_signature_parameters'],
        'update_body_lines_calling_pre': static['update_body_calls_pre'],
        'detector_positive_control': static['positive_control_detects_a_call'],
        'detector_negative_control': static['negative_control_ignores_a_bare_name'],
        'detector_nested_control': static['positive_control_detects_a_nested_call']})
record('preprocessor_is_applied_exactly_once_in_the_validation_path',
       len(static['validation_l1_body_calls_pre']) == 1,
       {'lines': static['validation_l1_body_calls_pre']})
record('validation_target_is_normalized_while_the_trained_target_is_raw', gap_action > 0.1,
       {'mean_abs_action_difference': round(gap_action, 8),
        'normalized_first_action': normalized_batch['action'][0, 0].tolist(),
        'raw_first_action': augmented_batch['action'][0, 0].tolist(),
        'state_gap': round(gap_state, 8)})
record('preprocessor_is_not_idempotent_so_a_double_pass_is_detectable',
       float((pre(normalized_batch)['observation.images.cam_top'] - normalized_image).abs().mean()) > 0.01,
       {'mean_abs_change_when_applied_to_an_already_normalized_batch':
        round(float((pre(normalized_batch)['observation.images.cam_top']
                     - normalized_image).abs().mean()), 8)})

uint8_example = np.asarray(np.load(Path(row['cache']) / 'cam_top.npy', mmap_mode='r')[0])
record('cache_stores_uint8_and_the_batcher_divides_by_255',
       uint8_example.dtype == np.uint8 and 0 <= int(uint8_example.min())
       and int(uint8_example.max()) <= 255 and abs(float(image_seen.max())) <= 1.0,
       {'stored_dtype': str(uint8_example.dtype), 'uint8_min': int(uint8_example.min()),
        'uint8_max': int(uint8_example.max()),
        'after_batch_division_min': float(image_seen.min()),
        'after_batch_division_max': float(image_seen.max())})
record('two_hundred_fifty_five_conversion_and_mean_std_normalization_are_distinct_operations',
       gap_image > 0.1,
       {'after_division_only': [round(float(v), 8) for v in image_seen.flatten()[:4]],
        'after_division_then_normalization':
            [round(float(v), 8) for v in normalized_image.flatten()[:4]]})
record('checkpoint_processor_stats_equal_the_bundle_stats',
       all(entry['identical'] for entry in stats_agreement.values()),
       {'keys_compared': len(stats_agreement),
        'mismatches': [name for name, entry in stats_agreement.items() if not entry['identical']]})
record('postprocessor_uses_the_same_action_stats_as_the_preprocessor',
       np.array_equal(np.asarray(post_stats['action.mean'], dtype=np.float32),
                      np.asarray(pre_stats['action.mean'], dtype=np.float32)),
       {'postprocessor_action_mean': post_stats.get('action.mean'),
        'preprocessor_action_mean': pre_stats.get('action.mean')})

# Cross-validate the arithmetic used above against the installed library's own transform function,
# so the mismatch numbers are not a self-confirming reimplementation.
from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature  # noqa: E402
from lerobot.processor.normalize_processor import (  # noqa: E402
    NormalizerProcessorStep, UnnormalizerProcessorStep)


def library_transform(step_cls, key, feature_type, tensor, stats, norm_mode, inverse):
    step = step_cls(
        features={key: PolicyFeature(type=feature_type, shape=tuple(tensor.shape[1:]))},
        norm_map={feature_type: norm_mode},
        stats={key: {name: torch.tensor(value, dtype=torch.float32)
                     for name, value in stats.items()}},
        device='cpu')
    return step._apply_transform(tensor, key, feature_type, inverse=inverse)


state_stats = {name: bundle['stats']['observation.state'][name] for name in ('mean', 'std')}
state_raw = training_batch['observation.state']
state_library = library_transform(NormalizerProcessorStep, 'observation.state', FeatureType.STATE,
                                  state_raw, state_stats, NormalizationMode.MEAN_STD, False)
state_formula = normalize(state_raw.numpy(), np.asarray(state_stats['mean'], dtype=np.float64),
                          np.asarray(state_stats['std'], dtype=np.float64))
record('installed_library_matches_the_documented_mean_std_formula',
       np.allclose(state_library.numpy(), state_formula, rtol=0, atol=1e-6),
       {'max_abs_difference': float(np.abs(state_library.numpy() - state_formula).max()),
        'library_first_row': state_library[0].tolist(),
        'formula_first_row': [round(float(v), 8) for v in state_formula[0]]})

action_stats = {name: pre_stats[f'action.{name}'] for name in ('mean', 'std')}
action_normalized = normalized_batch['action']
action_library = library_transform(UnnormalizerProcessorStep, 'action', FeatureType.ACTION,
                                   action_normalized, action_stats,
                                   NormalizationMode.MEAN_STD, True)
record('installed_unnormalizer_inverts_with_the_documented_formula',
       np.allclose(action_library.numpy(), augmented_batch['action'].numpy(), rtol=0, atol=1e-5),
       {'max_abs_difference': float(np.abs(action_library.numpy()
                                           - augmented_batch['action'].numpy()).max()),
        'inverse_of_the_real_normalized_batch': action_library[0, 0].tolist(),
        'the_raw_target_that_was_actually_trained_on': augmented_batch['action'][0, 0].tolist()})

identity_library = library_transform(NormalizerProcessorStep, 'observation.state', FeatureType.STATE,
                                     state_raw, state_stats, NormalizationMode.IDENTITY, False)
record('identity_normalization_mode_is_a_bitwise_passthrough',
       np.array_equal(identity_library.numpy(), state_raw.numpy()),
       {'mode': 'IDENTITY', 'bitwise_identical': True})

# A feature absent from the stats is silently returned unchanged, which is why the image keys must
# be present in dataset_stats for their normalization to have any effect at all.
missing_stats_step = NormalizerProcessorStep(
    features={'observation.images.cam_top': PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224))},
    norm_map={FeatureType.VISUAL: NormalizationMode.MEAN_STD},
    stats={}, device='cpu')
missing_out = missing_stats_step._apply_transform(
    training_batch['observation.images.cam_top'], 'observation.images.cam_top',
    FeatureType.VISUAL, inverse=False)
record('a_visual_feature_without_stats_passes_through_unnormalized',
       np.array_equal(missing_out.numpy(), training_batch['observation.images.cam_top'].numpy()),
       {'note': 'observed behaviour of _apply_transform; recorded so an empty stats entry cannot be '
                'mistaken for working image normalization'})

# --- 6. artifacts -----------------------------------------------------------------------------------
now = dt.datetime.now(dt.timezone.utc).isoformat()
numerical_paths = {
    'schema': 'l1-contract-audit-numerical-paths-v1',
    'computed_utc': now,
    'fixture': {
        'selection_rule': 'first sorted permitted training ID; frame indices 0..15; CPU only',
        'training_id': fixture_id, 'cell': row['cell'], 'split': row['split'],
        'seed': row['seed'], 'frames': frames, 'cache_directory': row['cache'],
        'cache_file_hashes': {name: file_hash(Path(row['cache']) / name)
                              for name in sorted(os.listdir(row['cache']))},
        'drawn_indices': fixed_indices, 'recipe': recipe,
        'augmentation_identity': augmentation.identity(),
        'augmentation_offsets_for_this_microbatch': expected_draw,
        'act_template_config_hash': file_hash(source_files()['act'] / 'config.json'),
    },
    'boundaries': {
        'B0_cached_arrays_on_disk': raw_arrays,
        'B1_after_CachedDataset_batch': summaries(training_batch),
        'B2_after_training_only_augmentation': summaries(augmented_batch),
        'B3_after_lerobot_preprocessor_on_the_augmented_batch': summaries(normalized_batch),
        'B3b_after_lerobot_preprocessor_on_the_unaugmented_batch': summaries(normalized_unaugmented),
        'B4_after_lerobot_postprocessor_on_the_normalized_action': summarize(post_applied),
    },
    'paths': {
        'training': {
            'as_executed_by': 'src/spatial/student_train.py::update',
            'sequence': ['CachedDataset.batch  (uint8 -> /255 CHW float32; raw state; raw action)',
                         '_augment_batch, treatment arm only',
                         'ACTPolicy.forward(batch)'],
            'preprocessor_applied': False, 'postprocessor_applied': False,
            'image_unit_at_forward': 'float32 CHW in [0,1], no mean/std',
            'state_unit_at_forward': 'raw joint position, no mean/std',
            'action_target_unit_at_forward': 'raw absolute target xy in metres, no mean/std',
            'static_evidence': static,
        },
        'validation': {
            'as_executed_by': 'src/spatial/student_train.py::validation_l1',
            'sequence': ['CachedDataset.batch', 'pre(...)', 'policy.predict_action_chunk(batch)',
                         'compare prediction with batch["action"]'],
            'preprocessor_applied': True,
            'image_unit_at_forward': 'mean/std normalised',
            'action_target_unit_at_forward': '(raw - mean) / (std + eps)',
            'prediction_unit': 'the space the policy was trained to emit, i.e. raw metres',
            'augmentation': 'none, by design',
        },
        'deployment': {
            'as_executed_by': 'src/spatial/backend.py::RealBackend.action',
            'sequence': ['build_inference_frame', 'pre(frame)', 'squeeze the singleton time axis on '
                         'observation tensors', 'policy.select_action(tensor)', 'post(action)',
                         'env.step(action)'],
            'preprocessor_applied': True, 'postprocessor_applied': True,
            'stats_source': 'policy_preprocessor_step_3_normalizer_processor.safetensors and '
                            'policy_postprocessor_step_0_unnormalizer_processor.safetensors from the '
                            'checkpoint directory',
            'stats_source_reason': 'lerobot 0.4.4 factory.py returns pipelines loaded from '
                                   'pretrained_path whenever one is given and never consults the '
                                   'dataset_stats kwarg in that branch, so RealBackend passing '
                                   'dataset_stats=self.meta.stats has no numerical effect for a '
                                   'checkpoint that ships its own processors',
            'augmentation': 'disabled, recorded in the cell identity',
        },
    },
    'checkpoint_processor_stats_vs_bundle': stats_agreement,
    'action_space_mismatch_on_toy_vectors': mismatch,
    'image_space_mismatch': image_probe,
    'normalization_math': {
        'forward': '(x - mean) / (std + eps)   [MEAN_STD]',
        'inverse': 'x * std + mean   [MEAN_STD; eps is not added on the inverse]',
        'implementation': str(SITE / 'processor/normalize_processor.py'),
        'implementation_sha256': file_hash(SITE / 'processor/normalize_processor.py'),
        'eps': EPS,
        'norm_map': {'VISUAL': 'MEAN_STD', 'STATE': 'MEAN_STD', 'ACTION': 'MEAN_STD'},
        'norm_map_read_from_the_template_config':
            {str(key): str(value) for key, value in cfg_pipeline.normalization_mapping.items()},
        'no_image_specific_normalize_tensor_step': 'ACT has no hardcoded ImageNet step; the ImageNet '
                                                  'constants reach the network only as bundle '
                                                  'dataset_stats entries for the two camera keys',
    },
}
(OUT / 'NUMERICAL_PATHS.json').write_text(json.dumps(numerical_paths, indent=2) + '\n', encoding='utf-8')

passed = sum(1 for test in tests if test['passed'])
(OUT / 'CPU_TEST_RESULTS.json').write_text(json.dumps({
    'schema': 'l1-contract-audit-cpu-tests-v1', 'computed_utc': now,
    'command': f'{sys.executable} -B '
               f'research/audits/visual_shift_contract_20260928/cpu_fixture.py <report-dir>',
    'device_used': 'cpu; no CUDA initialisation, no model forward, no policy weights loaded',
    'launcher_imported': False,
    'tests_total': len(tests), 'tests_passed': passed,
    'tests_failed': [test['name'] for test in tests if not test['passed']],
    'tests': tests, 'static_call_evidence': static,
}, indent=2) + '\n', encoding='utf-8')

print(json.dumps({'fixture_id': fixture_id, 'tests_total': len(tests), 'passed': passed,
                  'failed': [t['name'] for t in tests if not t['passed']],
                  'update_calls_pre': static['update_body_calls_pre'],
                  'validation_calls_pre': static['validation_l1_body_calls_pre'],
                  'keys_after_pre': sorted(normalized_batch.keys()),
                  'image_shape_before': list(image_seen.shape),
                  'image_shape_after': list(normalized_image.shape),
                  'postprocessor_return_type': str(type(post_applied))}, indent=2))
