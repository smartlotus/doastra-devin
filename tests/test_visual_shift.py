"""Pure checks for the frozen visual-shift operator, its private RNG and the pilot contracts.

These tests establish the identity of the transform and the isolation of its random stream. They
do not and cannot establish any policy benefit.
"""
import copy
import math
import random
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))

from research.generalization import visual_shift as vs  # noqa: E402
from research.generalization import visual_shift_pilot as pilot  # noqa: E402
from research.generalization import visual_shift_analysis as analysis  # noqa: E402


def sample_images(count=4, seed=7):
    rng = np.random.default_rng(seed)
    return rng.random((count, 3, 224, 224)).astype(np.float32)


class ShiftOperatorTests(unittest.TestCase):
    def test_identity_is_bitwise_unchanged(self):
        images = sample_images(3)
        out = vs.shift_image(images[0], 0, 0)
        self.assertTrue(np.array_equal(out, images[0]))
        self.assertEqual(out.dtype, images[0].dtype)
        self.assertEqual(out.shape, images[0].shape)

    def test_all_289_offsets_match_an_independent_reference(self):
        images = sample_images(1, seed=11)[0]
        offsets = vs.all_offsets()
        self.assertEqual(len(offsets), 289)
        for dy, dx in offsets:
            expected = vs.reference_pad_and_slice(images, dy, dx)
            actual = vs.shift_image(images, dy, dx)
            self.assertTrue(np.array_equal(actual, expected),
                            f'pad-and-slice mismatch at dy={dy},dx={dx}')

    def test_shape_dtype_and_range_are_preserved(self):
        images = sample_images(2)
        for dy, dx in ((-8, 8), (8, -8), (5, -3), (0, 0)):
            out = vs.shift_image(images, dy, dx)
            self.assertEqual(out.shape, (2, 3, 224, 224))
            self.assertEqual(out.dtype, np.float32)
            self.assertLessEqual(float(out.max()), float(images.max()))
            self.assertGreaterEqual(float(out.min()), float(images.min()))

    def test_crop_origin_sign_moves_content_the_other_way(self):
        # output[o] = source[o + (dy,dx)]: a content pixel appears at o - offset, so the content
        # moves opposite to the crop-origin displacement, as the charter states.
        image = np.zeros((3, 224, 224), dtype=np.float32)
        image[:, 100, 120] = 1.0
        shifted = vs.shift_image(image, dy=1, dx=1)
        self.assertEqual(float(shifted[:, 99, 119].sum()), 3.0)
        self.assertEqual(float(shifted[:, 100, 120].sum()), 0.0)
        back = vs.shift_image(shifted, dy=-1, dx=-1)
        self.assertEqual(float(back[:, 100, 120].sum()), 3.0)

    def test_replication_adds_no_new_values(self):
        rng = np.random.default_rng(3)
        image = rng.random((3, 224, 224)).astype(np.float32) * 0.37
        for dy, dx in ((8, 8), (-8, 8), (8, -8), (-8, -8)):
            out = vs.shift_image(image, dy, dx)
            allowed = set(np.unique(image).tolist())
            self.assertTrue(set(np.unique(out).tolist()) <= allowed)

    def test_central_region_survives_every_allowed_offset(self):
        image = np.zeros((3, 224, 224), dtype=np.float32)
        image[:, 108:116, 108:116] = 1.0  # entirely inside the central 208x208 source region
        for dy, dx in vs.all_offsets():
            out = vs.shift_image(image, dy, dx)
            # Every pixel of a wholly-central patch is retained; only its position moves.
            self.assertEqual(float(out.sum()), 3.0 * 64.0)
            self.assertEqual(int((out > 0).any(axis=0).sum()), 64)

    def test_history_shares_one_offset_per_camera(self):
        frames = np.tile(sample_images(1, seed=5)[0], (4, 1, 1, 1))
        out = vs.shift_history(frames, 3, -2)
        for frame in out:
            self.assertTrue(np.array_equal(frame, vs.shift_image(frames[0], 3, -2)))

    def test_offset_outside_frozen_range_is_refused(self):
        image = sample_images(1)[0]
        for dy, dx in ((9, 0), (-9, 0), (0, 9), (0, -9)):
            with self.assertRaises(ValueError):
                vs.shift_image(image, dy, dx)

    def test_no_interpolation_or_resize_is_performed(self):
        image = np.zeros((3, 224, 224), dtype=np.float32)
        image[:, 50, 50] = 1.0
        out = vs.shift_image(image, dy=8, dx=8)
        # A single interior pixel relocates as a single pixel: no smoothing, no resizing, and the
        # replicated borders of this all-zero image stay zero.
        self.assertEqual(float(out.sum()), 3.0)
        self.assertEqual(float(out[:, 42, 42].sum()), 3.0)
        self.assertEqual(sorted(np.unique(out).tolist()), [0.0, 1.0])


class PrivateRngTests(unittest.TestCase):
    def test_global_streams_and_sampler_are_untouched(self):
        import pickle
        before = pickle.dumps((random.getstate(), np.random.get_state()))
        rng = vs.AugmentationRNG(vs.augmentation_seed('test', 'global'), label='x')
        for _ in range(5):
            rng.draw_batch(4)
        self.assertEqual(before, pickle.dumps((random.getstate(), np.random.get_state())))

    def test_augmentation_does_not_advance_the_sample_stream(self):
        from spatial.student_data import SampleStream
        plain = SampleStream([30, 40], 101)
        alongside = SampleStream([30, 40], 101)
        rng = vs.AugmentationRNG(vs.augmentation_seed('test', 'stream'), label='x')
        for _ in range(6):
            plain.draw(4)
            alongside.draw(4)
            rng.draw_batch(4)          # interleaved augmentation draws
        self.assertEqual(plain.draw(4), alongside.draw(4))
        self.assertEqual(plain.state(), alongside.state())

    def test_shared_bernoulli_and_independent_camera_offsets(self):
        rng = vs.AugmentationRNG(vs.augmentation_seed('test', 'cameras'), label='x')
        drawn = rng.draw_batch(64)
        both = sum(1 for index in drawn['enabled'] if drawn['enabled'][index])
        self.assertGreater(both, 0)
        self.assertLess(both, 64)
        for index in drawn['cam_top']:
            self.assertIn(index, drawn['cam_side'])
        for offsets in (drawn['cam_top'], drawn['cam_side']):
            for dy, dx in offsets.values():
                self.assertTrue(-8 <= dy <= 8 and -8 <= dx <= 8)
        differing = [(offsets) for offsets in
                     ((drawn['cam_top'][i], drawn['cam_side'][i]) for i in drawn['cam_top'])
                     if offsets[0] != offsets[1]]
        self.assertTrue(differing, 'camera offsets should be independent, not copies')

    def test_disabled_examples_keep_both_images_exactly(self):
        rng = vs.AugmentationRNG(vs.augmentation_seed('test', 'identity'), label='x')
        images = sample_images(8, seed=13)
        shift = vs.VisualShift(rng)
        drawn = shift.offsets(8)
        out = shift.apply_with(drawn, {'cam_top': images, 'cam_side': images.copy()})
        self.assertEqual(rng.state(), shift.rng.state())
        for index, enabled in enumerate(drawn['enabled']):
            if not enabled:
                self.assertTrue(np.array_equal(out['cam_top'][index], images[index]))
                self.assertTrue(np.array_equal(out['cam_side'][index], images[index]))

    def test_rng_state_roundtrip_reproduces_the_offset_sequence(self):
        first = vs.AugmentationRNG(vs.augmentation_seed('test', 'resume'), label='x')
        prefix = first.draw_batch(4)
        state = copy.deepcopy(first.state())
        expected = [first.draw_batch(4) for _ in range(4)]
        second = vs.AugmentationRNG(vs.augmentation_seed('test', 'resume'), label='x')
        second.restore(state)
        for want in expected:
            self.assertEqual(second.draw_batch(4), want)

    def test_a_seed_difference_changes_the_schedule(self):
        one = vs.AugmentationRNG(vs.augmentation_seed('test', 'seed', 1), label='x')
        two = vs.AugmentationRNG(vs.augmentation_seed('test', 'seed', 2), label='x')
        self.assertNotEqual([one.draw_batch(8) for _ in range(2)], [two.draw_batch(8) for _ in range(2)])


def pinned_torch_shift(drawn):
    """A torch shift whose offsets are pinned, so the operator can be checked against the pure one."""
    from research.generalization import visual_shift_training as training
    shift = training.TorchVisualShift(vs.AugmentationRNG(0, label='pinned'), enabled=True)

    def offsets(count):
        if count != drawn['count']:
            raise ValueError('the pinned offsets do not match this batch size')
        return drawn

    shift.offsets = offsets
    return shift


class TorchAdapterTests(unittest.TestCase):
    def test_torch_operator_matches_the_pure_reference_for_every_offset(self):
        import torch
        from research.generalization import visual_shift_training as training
        rng = np.random.default_rng(5)
        images = torch.from_numpy(rng.random((1, 3, 224, 224)).astype(np.float32))
        for dy, dx in vs.all_offsets():
            out = pinned_torch_shift({'count': 1, 'enabled': [True],
                                      'cam_top': {0: (dy, dx)}, 'cam_side': {0: (dy, dx)}}).apply_batch(
                {'cam_top': images, 'cam_side': images * 2})
            expected = vs.shift_image(images[0].numpy(), dy, dx)
            expected_side = vs.shift_image((images * 2)[0].numpy(), dy, dx)
            self.assertTrue(torch.equal(out['cam_top'][0], torch.from_numpy(expected)),
                            f'torch mismatch at dy={dy},dx={dx}')
            self.assertTrue(torch.equal(out['cam_side'][0], torch.from_numpy(expected_side)),
                            f'torch side mismatch at dy={dy},dx={dx}')

    def test_disabled_batch_returns_the_original_tensors(self):
        import torch
        from research.generalization import visual_shift_training as training
        images = torch.rand(2, 3, 224, 224)
        other = images * 2
        out = pinned_torch_shift({'count': 2, 'enabled': [False, False],
                                 'cam_top': {}, 'cam_side': {}}).apply_batch(
            {'cam_top': images, 'cam_side': other})
        self.assertTrue(torch.equal(out['cam_top'], images))
        self.assertTrue(torch.equal(out['cam_side'], other))

    def test_mixed_batch_keeps_disabled_examples_bitwise_and_shifts_enabled_ones(self):
        """The common training case: p=0.5 over a micro-batch mixes enabled and disabled examples."""
        import torch
        from research.generalization import visual_shift_training as training
        rng = np.random.default_rng(21)
        images = torch.from_numpy(rng.random((4, 3, 224, 224)).astype(np.float32))
        other = images * 0.5
        drawn = {'count': 4, 'enabled': [True, False, True, False],
                 'cam_top': {0: (-8, 8), 2: (8, -8)},
                 'cam_side': {0: (0, 0), 2: (-8, -8)}}
        out = pinned_torch_shift(drawn).apply_batch({'cam_top': images, 'cam_side': other})
        # enabled examples carry their camera-specific crop
        self.assertTrue(torch.equal(out['cam_top'][0], torch.from_numpy(
            vs.shift_image(images[0].numpy(), -8, 8))))
        self.assertTrue(torch.equal(out['cam_top'][2], torch.from_numpy(
            vs.shift_image(images[2].numpy(), 8, -8))))
        # disabled examples are bitwise unchanged
        self.assertTrue(torch.equal(out['cam_top'][1], images[1]))
        self.assertTrue(torch.equal(out['cam_top'][3], images[3]))
        # dy=dx=0 is an enabled example whose image is bitwise unchanged
        self.assertTrue(torch.equal(out['cam_side'][0], other[0]))
        self.assertTrue(torch.equal(out['cam_side'][2], torch.from_numpy(
            vs.shift_image(other[2].numpy(), -8, -8))))
        self.assertTrue(torch.equal(out['cam_side'][1], other[1]))

    def test_one_offset_is_shared_across_an_example_history(self):
        import torch
        from research.generalization import visual_shift_training as training
        rng = np.random.default_rng(9)
        history = torch.from_numpy(rng.random((1, 4, 3, 224, 224)).astype(np.float32))
        out = pinned_torch_shift({'count': 1, 'enabled': [True],
                                  'cam_top': {0: (-8, 8)}, 'cam_side': {0: (8, -8)}}).apply_batch(
            {'cam_top': history, 'cam_side': history})
        for frame in range(4):
            expected = vs.shift_image(history[0, frame].numpy(), -8, 8)
            self.assertTrue(torch.equal(out['cam_top'][0, frame], torch.from_numpy(expected)))
        self.assertTrue(torch.equal(out['cam_side'][0, frame], torch.from_numpy(
            vs.shift_image(history[0, frame].numpy(), 8, -8))))


class SpecTests(unittest.TestCase):
    def test_spec_is_the_frozen_one(self):
        spec = vs.spec()
        self.assertEqual(spec['probability_per_sample'], 0.5)
        self.assertEqual(spec['pad_pixels'], 8)
        self.assertEqual(spec['offset_range_inclusive'], [-8, 8])
        self.assertEqual(spec['output_hw'], [224, 224])
        self.assertEqual(spec['central_region_retained'], [208, 208])
        self.assertEqual(spec['evaluation_augmentation'], 'always_disabled')
        self.assertTrue(spec['not_invertible_border_loss'])
        self.assertTrue(spec['training_only'])

    def test_conditions_are_the_frozen_five(self):
        self.assertEqual(vs.EVALUATION_CONDITIONS,
                         ('home', 'joint_x_m020', 'joint_x_p020', 'joint_y_m020', 'joint_y_p020'))


class PilotContractTests(unittest.TestCase):
    def config(self):
        return pilot.load_config(ROOT / 'configs/generalization/l1_visual_shift_v1.json')

    def test_executable_config_is_accepted_and_bound(self):
        cfg = self.config()
        self.assertEqual(len(cfg['data']['training_ids']), 24)
        self.assertEqual(cfg['training']['updates'], 5000)
        self.assertEqual(cfg['training']['schedule_denominator'], 5000)
        self.assertEqual(cfg['training']['selection'], 'final_step_005000')
        self.assertEqual(cfg['optimizer_seeds'], [4401, 4402, 4403])
        self.assertEqual(cfg['budget']['total_active_hours_cap'], 24)
        self.assertFalse(cfg['budget']['authorization'])

    def test_rejects_a_tune_after_the_fact(self):
        cfg = self.config()
        broken = copy.deepcopy(cfg)
        broken['augmentation']['pad_pixels'] = 12
        with self.assertRaises(ValueError):
            pilot.validate(broken)
        broken = copy.deepcopy(cfg)
        broken['augmentation']['probability_per_sample'] = 0.75
        with self.assertRaises(ValueError):
            pilot.validate(broken)
        broken = copy.deepcopy(cfg)
        broken['training']['schedule_denominator'] = 100
        with self.assertRaises(ValueError):
            pilot.validate(broken)
        broken = copy.deepcopy(cfg)
        broken['optimizer_seeds'] = [4401, 4402, 4403, 4500]
        with self.assertRaises(ValueError):
            pilot.validate(broken)

    def test_matrix_is_six_models_thirty_cells_three_thousand_episodes(self):
        cfg = self.config()
        matrix = pilot.matrix(cfg)
        self.assertEqual(matrix['models'], 6)
        self.assertEqual(matrix['cells'], 30)
        self.assertEqual(matrix['episodes'], 3000)
        self.assertEqual(matrix['independent_data_cohorts'], 0)
        self.assertEqual(len({cell['checkpoint'] for cell in matrix['evaluation_cells']}), 6)
        for cell in matrix['evaluation_cells']:
            self.assertNotIn('augmented', cell['checkpoint'])

    def test_evaluation_windows_are_disjoint_and_nine_blocks_apart(self):
        cfg = self.config()
        spans = [set(range(w['seed_base'], w['seed_base'] + w['count']))
                 for w in cfg['evaluation_windows']]
        for i in range(len(spans)):
            for j in range(i + 1, len(spans)):
                self.assertFalse(spans[i] & spans[j])
        self.assertEqual(sorted(cfg['seed_audit']['named_used_evaluation_seed_bases'])[-1], 140000)

    def test_duplicate_training_jobs_are_rejected(self):
        cfg = self.config()
        broken = copy.deepcopy(cfg)
        broken['arms'] = ['C', 'C']
        with self.assertRaises(ValueError):
            pilot.validate(broken)

    def test_cost_forecast_requires_measurements(self):
        cfg = self.config()
        with self.assertRaises(ValueError):
            pilot.cost_forecast(cfg)

    def test_cost_forecast_arithmetic_matches_the_r6_formula(self):
        cfg = self.config()
        forecast = pilot.cost_forecast(
            cfg, training_seconds={'C': 1400.0, 'T': 1500.0},
            evaluation_seconds={'C': 30000.0, 'T': 30000.0}, overhead_seconds=600.0)
        subtotal = 3 * 1400.0 + 3 * 1500.0 + 30000.0 + 30000.0 + 600.0
        self.assertAlmostEqual(forecast['subtotal_seconds'], subtotal)
        self.assertAlmostEqual(forecast['forecast_seconds'], 1.25 * subtotal)
        self.assertAlmostEqual(forecast['forecast_hours'], 1.25 * subtotal / 3600.0)
        self.assertEqual(forecast['cap_hours'], 24)

    def test_a_two_times_evaluation_scenario_is_reported_before_measurement(self):
        cfg = self.config()
        conservative = 3000 * cfg['timing']['retrospective_anchors']['derived_seconds_per_episode'] * 2
        self.assertAlmostEqual(conservative / 3600.0, 10.518, places=2)

    def test_launch_requires_an_explicit_authorization_file(self):
        marker = ROOT / pilot.LAUNCH_MARKER
        if marker.exists():
            self.skipTest('an authorization file is present in this workspace')
        with self.assertRaises(PermissionError):
            pilot.require_launch_authorization('a test action')

    def test_training_recipe_keeps_the_bound_values(self):
        from research.generalization import visual_shift_training as training
        recipe = training.training_recipe(4401)
        self.assertEqual(recipe['updates'], 5000)
        self.assertEqual(recipe['microbatch'], 4)
        self.assertEqual(recipe['accumulate'], 4)
        self.assertEqual(recipe['warmup'], 500)
        self.assertEqual(recipe['checkpoint_every'], 1000)
        self.assertEqual(recipe['precision'], 'float32')
        self.assertEqual(recipe['initialization'], 'imagenet_backbone_random_policy')
        self.assertEqual(recipe['seed'], 4401)

    def test_final_checkpoint_is_the_last_update_not_validation_best(self):
        from research.generalization import visual_shift_training as training
        self.assertEqual(training.final_checkpoint('runs/x'),
                         Path('runs/x') / 'checkpoints' / 'step_005000')


class ScreenTests(unittest.TestCase):
    def records(self, per_condition):
        rows = []
        for seed, cells in per_condition.items():
            for condition, arms in cells.items():
                for arm, successes in arms.items():
                    for index in range(100):
                        rows.append({'condition': condition, 'arm': arm,
                                     'optimizer_seed': seed, 'valid': True,
                                     'success': index < successes})
        return rows

    def test_all_screens_pass_gives_promising(self):
        per_condition = {}
        for seed in (4401, 4402, 4403):
            per_condition[seed] = {name: {'C': 20, 'T': 30} for name in analysis.ALL}
        effects = analysis.paired_effects(self.records(per_condition), [4401, 4402, 4403])
        checks = analysis.screens(effects, [4401, 4402, 4403],
                                  {'models_complete': 6, 'models_expected': 6,
                                   'cells_pass': 30, 'cells_expected': 30}, True)
        verdict = analysis.decide(checks, {'G': {}, 'H': {}}, effects, [4401, 4402, 4403])
        self.assertEqual(verdict['verdict'], 'PROMISING_CONDITIONAL_SIGNAL')

    def test_home_loss_names_an_observed_tradeoff(self):
        per_condition = {}
        for seed in (4401, 4402, 4403):
            per_condition[seed] = {name: {'C': 20, 'T': 30} for name in analysis.ALL}
            per_condition[seed]['home'] = {'C': 30, 'T': 20}
        effects = analysis.paired_effects(self.records(per_condition), [4401, 4402, 4403])
        checks = analysis.screens(effects, [4401, 4402, 4403],
                                  {'models_complete': 6, 'models_expected': 6,
                                   'cells_pass': 30, 'cells_expected': 30}, True)
        verdict = analysis.decide(checks, {'G': {}, 'H': {}}, effects, [4401, 4402, 4403])
        self.assertEqual(verdict['verdict'], 'OBSERVED_TRADEOFF')

    def test_missing_shift_screen_gives_not_worth_replication(self):
        per_condition = {}
        for seed in (4401, 4402, 4403):
            per_condition[seed] = {name: {'C': 20, 'T': 22} for name in analysis.ALL}
        effects = analysis.paired_effects(self.records(per_condition), [4401, 4402, 4403])
        checks = analysis.screens(effects, [4401, 4402, 4403],
                                  {'models_complete': 6, 'models_expected': 6,
                                   'cells_pass': 30, 'cells_expected': 30}, True)
        verdict = analysis.decide(checks, {'G': {}, 'H': {}}, effects, [4401, 4402, 4403])
        self.assertEqual(verdict['verdict'], 'NOT_WORTH_REPLICATION_AT_THIS_BUDGET')

    def test_incomplete_matrix_gives_no_efficacy_verdict(self):
        per_condition = {}
        for seed in (4401, 4402, 4403):
            per_condition[seed] = {name: {'C': 20, 'T': 60} for name in analysis.ALL}
        effects = analysis.paired_effects(self.records(per_condition), [4401, 4402, 4403])
        checks = analysis.screens(effects, [4401, 4402, 4403],
                                  {'models_complete': 4, 'models_expected': 6,
                                   'cells_pass': 18, 'cells_expected': 30}, True)
        verdict = analysis.decide(checks, {'G': {}, 'H': {}}, effects, [4401, 4402, 4403])
        self.assertEqual(verdict['verdict'], 'TECHNICALLY_INCOMPLETE_OR_INADMISSIBLE')

    def test_initial_success_is_policy_independent_and_excluded_from_validity(self):
        rows = self.records({4401: {name: {'C': 20, 'T': 20} for name in analysis.ALL}})
        for row in rows[:10]:
            row['valid'] = False
            row['success'] = True
        cell = analysis.cell_rate(rows, 'home', 'C')
        self.assertEqual(cell['valid'], 90)
        self.assertEqual(cell['successes'], 10)
        self.assertEqual(cell['rate'], 10 / 90)

    def test_dG_is_macro_averaged_over_the_four_shifted_conditions(self):
        per_condition = {4401: {'home': {'C': 50, 'T': 50},
                                'joint_x_m020': {'C': 10, 'T': 15},
                                'joint_x_p020': {'C': 20, 'T': 25},
                                'joint_y_m020': {'C': 30, 'T': 35},
                                'joint_y_p020': {'C': 40, 'T': 45}}}
        effects = analysis.paired_effects(self.records(per_condition), [4401])
        self.assertAlmostEqual(effects['dG'][4401], 0.05)
        self.assertAlmostEqual(effects['dH'][4401], 0.0)

    def test_t_interval_is_descriptive_and_reported_with_raw_differences(self):
        interval = analysis.mean_interval([0.03, 0.04, 0.05])
        self.assertEqual(interval['df'], 2)
        self.assertAlmostEqual(interval['mean'], 0.04)
        self.assertIsNotNone(interval['half_width'])
        self.assertIn('descriptive', interval['note'])

    def test_screen_set_cannot_be_silently_changed(self):
        with self.assertRaises(ValueError):
            analysis.decide({'mean_dG': {'pass': True}}, {}, {'dG': {}, 'dH': {}}, [4401])


if __name__ == '__main__':
    unittest.main()
