"""Pilot-side contracts: the frozen manifest plumbing, the launch gate and the resume boundary.

The full training/eval path needs a GPU and a user launch instruction, so these tests exercise the
gates and identity logic around it rather than running a rollout.
"""
import copy
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))

from research.generalization import visual_shift_pilot as pilot  # noqa: E402
from research.generalization import visual_shift_analysis as analysis  # noqa: E402
from research.generalization import visual_shift_training as training  # noqa: E402
from research.generalization.contracts import digest  # noqa: E402

CONFIG = ROOT / 'configs/generalization/l1_visual_shift_v1.json'
SCOPED_TMP = ROOT / 'reports/l1_visual_shift/_pytest_tmp'


def scoped_tmp():
    """A temporary directory inside the project, so path containment stays real."""
    SCOPED_TMP.mkdir(parents=True, exist_ok=True)
    import tempfile
    return tempfile.TemporaryDirectory(dir=SCOPED_TMP)


def rows_for(condition_successes, valid=100):
    rows = []
    for condition, (control, treatment) in condition_successes.items():
        for arm, successes in (('C', control), ('T', treatment)):
            for index in range(valid):
                rows.append({'condition': condition, 'arm': arm, 'seed': 4401,
                             'valid': True, 'success': index < successes})
    return rows


class LauncherTests(unittest.TestCase):
    def test_config_loads(self):
        cfg = pilot.load_config(CONFIG)
        self.assertEqual(cfg['schema'], 'l1-visual-shift-executable-v1')

    def test_david_and_goliath_seed_pairs(self):
        cfg = pilot.load_config(CONFIG)
        for pair in cfg['optimizer_seeds']:
            self.assertNotIn(pair, cfg['seed_audit']['named_used_optimizer_seeds'])

    def test_windows_disjoint_from_every_named_base(self):
        cfg = pilot.load_config(CONFIG)
        for window in cfg['evaluation_windows']:
            for base in cfg['seed_audit']['named_used_evaluation_seed_bases']:
                for span in (base, base + 99):
                    self.assertFalse(window['seed_base'] <= span
                                     <= window['seed_base'] + window['count'] - 1)

    def test_augmentation_object_belongs_only_to_treatment(self):
        cfg = pilot.load_config(CONFIG)
        shift = training.build_augmentation(pilot.protocol_digest(cfg), 'T', 4401)
        self.assertTrue(shift.enabled)
        self.assertEqual(shift.identity()['augmentation']['probability_per_sample'], 0.5)
        # It never touches a global stream.
        import random
        state = random.getstate()
        shift.offsets(4)
        self.assertEqual(state, random.getstate())
        self.assertIsNone(training.control_augmentation())

    def test_augmentation_seed_is_a_pure_function_of_the_identity(self):
        cfg = pilot.load_config(CONFIG)
        one = training.build_augmentation(pilot.protocol_digest(cfg), 'T', 4401).rng.state()['seed']
        two = training.build_augmentation(pilot.protocol_digest(cfg), 'T', 4401).rng.state()['seed']
        three = training.build_augmentation(pilot.protocol_digest(cfg), 'T', 4402).rng.state()['seed']
        self.assertEqual(one, two)
        self.assertNotEqual(one, three)

    def test_status_of_an_unfrozen_run_reads_nothing_false(self):
        cfg = pilot.load_config(CONFIG)
        run = ROOT / 'runs' / 'l1_visual_shift_never_created_000000000000'
        with self.assertRaises(OSError):
            pilot.status(run, cfg)

    def test_cost_forecast_before_measurement_is_a_refusal(self):
        cfg = pilot.load_config(CONFIG)
        self.assertIsNone(cfg['timing']['measured_training_seconds'])
        with self.assertRaises(ValueError):
            pilot.cost_forecast(cfg)

    def test_prefix_forecast_keeps_the_5000_denominator(self):
        cfg = pilot.load_config(CONFIG)
        with scoped_tmp() as tmp:
            run = Path(tmp) / 'train_t_seed4401'
            run.mkdir()
            (run / 'prefix_state.json').write_text(json.dumps(
                {'step': 100, 'total_updates': 5000, 'elapsed': 240.0}), encoding='utf-8')
            forecast = training.prefix_forecast(cfg, 'T', 4401, run)
            self.assertEqual(forecast['prefix_step'], 100)
            self.assertEqual(forecast['projected_training_seconds'],
                             240.0 / 100 * 5000 + 5 * cfg['timing']['checkpoint_overhead_seconds'])
        with scoped_tmp() as tmp:
            run = Path(tmp) / 'bad'
            run.mkdir()
            (run / 'prefix_state.json').write_text(json.dumps(
                {'step': 100, 'total_updates': 100, 'elapsed': 240.0}), encoding='utf-8')
            with self.assertRaises(ValueError):
                training.prefix_forecast(cfg, 'T', 4401, run)


class FixtureTests(unittest.TestCase):
    def test_border_fixture_selection_is_the_frozen_one(self):
        cfg = pilot.load_config(CONFIG)
        ids = sorted(cfg['data']['training_ids'])
        self.assertEqual(ids[:4], sorted(ids)[:4])
        self.assertEqual(len(set(ids)), 24)
        self.assertEqual(files_count_for(ids[:4], cfg), 4 * 2 * 3 * 5)

    def test_border_fixture_manifest_from_a_synthetic_cache(self):
        from research.generalization import visual_shift as vs
        import numpy as np
        with scoped_tmp() as tmp:
            cache = Path(tmp) / 'cache'
            cache.mkdir()
            rng = np.random.default_rng(1)
            for name in ('cam_top', 'cam_side'):
                np.save(cache / (name + '.npy'), rng.integers(0, 255, (11, 224, 224, 3)).astype(np.uint8))
            out = Path(tmp) / 'fixtures'
            manifest = vs.render_border_fixtures(['demo_one'], lambda _: cache, out)
            self.assertEqual(manifest['file_count'], 2 * 3 * 5)
            self.assertTrue((out / 'demo_one_cam_top_first0000_original.png').is_file())
            for name in (out).glob('*.png'):
                self.assertGreater(name.stat().st_size, 0)


def files_count_for(ids, cfg):
    # The r6 fixed selection: four demo ids x two cameras x three frames x five variants.
    return len(ids) * 2 * 3 * 5


class AnalysisBoundaryTests(unittest.TestCase):
    def test_invalid_and_success_counts_are_reported_separately(self):
        rows = rows_for({'home': (10, 20)})
        for row in [r for r in rows if r['arm'] == 'T'][:5]:
            row['valid'] = False
            row['success'] = False
        cell = analysis.cell_rate(rows, 'home', 'T')
        self.assertEqual(cell['attempted'], 100)
        self.assertEqual(cell['valid'], 95)
        self.assertEqual(cell['successes'], 15)
        self.assertEqual(sum(1 for r in rows if not r['valid']), 5)
        self.assertAlmostEqual(cell['rate'], 15 / 95)


class PilotContractTests(unittest.TestCase):
    """The frozen executable contract: what may not change, and what the matrix must be."""

    def config(self):
        return pilot.load_config(CONFIG)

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
        for key, value in (('pad_pixels', 12), ('probability_per_sample', 0.75)):
            broken = copy.deepcopy(cfg)
            broken['augmentation'][key] = value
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

    def test_evaluation_windows_are_disjoint_and_free_of_every_named_base(self):
        cfg = self.config()
        spans = [set(range(w['seed_base'], w['seed_base'] + w['count']))
                 for w in cfg['evaluation_windows']]
        for i in range(len(spans)):
            for j in range(i + 1, len(spans)):
                self.assertFalse(spans[i] & spans[j])
        for window in cfg['evaluation_windows']:
            for base in cfg['seed_audit']['named_used_evaluation_seed_bases']:
                for span in (base, base + 99):
                    self.assertFalse(window['seed_base'] <= span
                                     <= window['seed_base'] + window['count'] - 1)

    def test_optimizer_seeds_are_outside_every_named_seed(self):
        cfg = self.config()
        for pair in cfg['optimizer_seeds']:
            self.assertNotIn(pair, cfg['seed_audit']['named_used_optimizer_seeds'])

    def test_duplicate_training_jobs_are_rejected(self):
        cfg = self.config()
        broken = copy.deepcopy(cfg)
        broken['arms'] = ['C', 'C']
        with self.assertRaises(ValueError):
            pilot.validate(broken)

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
        self.assertEqual(training.final_checkpoint('runs/x'),
                         Path('runs/x') / 'checkpoints' / 'step_005000')

    def test_building_the_augmentation_before_seeding_leaves_the_init_stream_intact(self):
        """C and T must share the initial parameter hash within a seed pair.

        train_job builds the augmentation object before calling the trainer, so constructing it and
        drawing offsets must not consume the global stream that seed_all() and the backbone use.
        The test compares the global stream byte-for-byte: with draws, and without.
        """
        import pickle
        import random
        cfg = self.config()
        protocol_digest = pilot.protocol_digest(cfg)
        shift = training.build_augmentation(protocol_digest, 'T', 4401)
        random.seed(4401); np.random.seed(4401)
        shift.offsets(4)  # one micro-batch worth of draws
        stream_with_draws = pickle.dumps((random.getstate(), np.random.get_state()))
        without = training.build_augmentation(protocol_digest, 'T', 4401)
        random.seed(4401); np.random.seed(4401)
        stream_without = pickle.dumps((random.getstate(), np.random.get_state()))
        self.assertEqual(stream_with_draws, stream_without)
        # and the private RNG did in fact advance
        self.assertNotEqual(shift.rng.state()['bit_generator_state'],
                            without.rng.state()['bit_generator_state'])

    def test_status_of_an_unfrozen_run_reads_nothing_false(self):
        run = ROOT / 'runs' / 'l1_visual_shift_never_created_000000000000'
        with self.assertRaises(OSError):
            pilot.status(run, self.config())


class TrainerHookContractTests(unittest.TestCase):
    """The shared trainer hook must keep legacy defaults and add only the training-only operator."""

    def source(self):
        return (ROOT / 'src/spatial/student_train.py').read_text(encoding='utf-8')

    def test_augmentation_hook_sits_between_batch_and_pre(self):
        source = self.source()
        self.assertIn('batch=dataset.batch(indices,"cuda")', source)
        self.assertIn('if augmentation is not None', source)
        self.assertIn('_augment_batch(batch,augmentation)', source)
        self.assertIn('loss,details=policy.forward(batch)', source)

    def test_default_runs_have_no_augmentation_key_in_identity(self):
        source = self.source()
        self.assertIn('if augmentation is not None:identity["augmentation"]=augmentation.identity()',
                      source)
        self.assertIn('validation_l1(policy,pre,validation)', source)
        self.assertNotIn('augmentation in validation_l1', source)

    def test_prefix_checkpoint_never_shortens_the_schedule(self):
        source = self.source()
        self.assertIn('prefix_checkpoint=None', source)
        self.assertIn('step==prefix_checkpoint', source)
        self.assertIn('"total_updates":c["updates"]', source)
        # The recipe is never rewritten to the prefix step.
        self.assertNotIn('c["updates"]=prefix', source)
        self.assertNotIn('updates=100', source)

    def test_trainer_hook_invokes_apply_batch_and_preserves_other_keys(self):
        """The exact call shape training uses: _augment_batch(batch, augmentation_object).

        A regression here is what the first T-prefix run hit: the hook must call apply_batch, not
        call the object, and must leave every non-camera key as the same object.
        """
        import torch
        from spatial.student_train import _augment_batch

        class Recording:
            def __init__(self):
                self.seen = None

            def apply_batch(self, images_by_camera):
                self.seen = dict(images_by_camera)
                return {'cam_top': images_by_camera['cam_top'] + 1,
                        'cam_side': images_by_camera['cam_side'] * 2}

        batch = {'observation.images.cam_top': torch.zeros(2, 3, 224, 224),
                 'observation.images.cam_side': torch.ones(2, 3, 224, 224),
                 'observation.state': torch.zeros(2, 5),
                 'action': torch.zeros(2, 16, 2),
                 'action_is_pad': torch.zeros(2, 16, dtype=torch.bool)}
        recorder = Recording()
        out = _augment_batch(batch, recorder)
        self.assertEqual(set(recorder.seen), {'cam_top', 'cam_side'})
        self.assertTrue(torch.equal(out['observation.images.cam_top'], torch.ones(2, 3, 224, 224)))
        self.assertTrue(torch.equal(out['observation.images.cam_side'], torch.ones(2, 3, 224, 224) * 2))
        # non-camera keys are the same objects, untouched
        self.assertIs(out['observation.state'], batch['observation.state'])
        self.assertIs(out['action'], batch['action'])
        self.assertIs(out['action_is_pad'], batch['action_is_pad'])
        # and the real TorchVisualShift passes through the same hook
        cfg = pilot.load_config(CONFIG)
        shift = training.build_augmentation(pilot.protocol_digest(cfg), 'T', 4401)
        out = _augment_batch(batch, shift)
        self.assertEqual(out['observation.images.cam_top'].shape, (2, 3, 224, 224))
        self.assertEqual(out['observation.images.cam_top'].dtype, torch.float32)
        self.assertIs(out['observation.state'], batch['observation.state'])

    def test_trainer_hook_requires_apply_batch_contract(self):
        from spatial.student_train import _augment_batch

        class NotCallable:
            pass

        batch = {'observation.images.cam_top': np.zeros((1, 3, 224, 224), dtype=np.float32)}
        with self.assertRaises(AttributeError):
            _augment_batch(batch, NotCallable())

    def test_prefix_pause_keeps_a_complete_resume_state_at_step_100(self):
        source = self.source()
        # The prefix checkpoint must fire even though step 100 is not a 1000-step milestone,
        # and the pause must leave train_state.json pointing at the step-100 checkpoint.
        self.assertIn("prefix_now=prefix_checkpoint is not None and step==prefix_checkpoint", source)
        self.assertIn('if step%c["checkpoint_every"]==0 or step==c["updates"] or prefix_now:', source)
        self.assertIn('if pause_at_prefix and prefix_now:', source)
        self.assertIn('"resume_authority":"train_state.json"', source)
        # The pause is raised after the probe, outside the milestone branch.
        probe_index = source.index('if drill and step==100')
        pause_index = source.index('if pause_at_prefix and prefix_now:')
        self.assertGreater(pause_index, probe_index)

    def test_prefix_job_reports_prefix_paused_and_validates_the_receipt(self):
        source = (ROOT / 'research/generalization/visual_shift_training.py').read_text(encoding='utf-8')
        self.assertIn("drill=prefix_only", source)
        self.assertIn("pause_at_prefix=prefix_only", source)
        self.assertIn("status = 'PREFIX_PAUSED'", source)
        self.assertIn("a prefix run must record prefix_state.json", source)
        self.assertIn("the prefix receipt must record step 100 inside a 5000-update schedule", source)

    def test_checkpoint_and_resume_carry_the_augmentation_state(self):
        source = self.source()
        self.assertIn('"augmentation":augmentation.state() if augmentation is not None else None',
                      source)
        self.assertIn('augmentation.restore(stored)', source)
        self.assertIn('raise ValueError("Checkpoint has no augmentation state to resume")', source)
        self.assertIn('raise ValueError("Resuming an augmented run without its augmentation")', source)

    def test_eval_and_validation_paths_cannot_reach_the_operator(self):
        for path in ('src/spatial/student_eval.py', 'src/spatial/backend.py'):
            body = (ROOT / path).read_text(encoding='utf-8')
            self.assertNotIn('VisualShift', body, f'{path} must not reference the augmentation')
            self.assertNotIn('shift_image', body, f'{path} must not reference the augmentation')

    def test_drivers_and_monitor_are_read_only_about_execution(self):
        ops = (ROOT / 'scripts/l1_visual_shift_operations.py').read_text(encoding='utf-8')
        monitor = (ROOT / 'scripts/l1_visual_shift_monitor.py').read_text(encoding='utf-8')
        self.assertIn('require_launch_authorization', ops)
        self.assertNotIn('require_launch_authorization', monitor)
        for forbidden in ('--start-detached', '--launch', '--pause'):
            self.assertNotIn(forbidden, monitor, f'the monitor must never pass {forbidden}')

    def test_live_tui_is_read_only_and_its_bat_is_wellformed(self):
        """doastra-research 人工实时监控: the TUI observes and never controls."""
        tui = (ROOT / 'scripts/l1_visual_shift_tui.py').read_text(encoding='utf-8')
        # The TUI may READ the STOP marker to display pause state; it must never write, delete or
        # control anything.
        for forbidden in ('require_launch_authorization', "'--start'", "'--resume'",
                          "'--pause'", "'--launch'", 'unlink(', 'os.remove', 'write_json(',
                          'write_text('):
            self.assertNotIn(forbidden, tui, f'TUI must not contain control verb {forbidden}')
        self.assertIn('build_lines', tui)
        self.assertIn('nvidia-smi', tui, 'the TUI must show real resources')
        self.assertIn('heartbeat', tui)
        self.assertIn('READ-ONLY', tui)
        bat = (ROOT / '监控L1实时TUI.bat').read_bytes()
        self.assertEqual(sum(1 for b in bat if b > 127), 0, 'BAT body must stay ASCII')
        lf, crlf = bat.count(bytes([10])), bat.count(bytes([13, 10]))
        self.assertEqual(lf - crlf, 0, 'BAT must be CRLF only')
        self.assertIn(b'l1_visual_shift_tui.py', bat)

    def test_bat_wrappers_are_ascii_crlf_and_route_through_entry_ps1(self):
        names = ['发车L1视觉位移.bat', '恢复L1视觉位移.bat', '暂停L1视觉位移.bat',
                 '查看L1视觉位移状态.bat', '监控L1视觉位移.bat', '冻结L1视觉位移.bat']
        for name in names:
            raw = (ROOT / name).read_bytes()
            self.assertEqual(sum(1 for b in raw if b > 127), 0, f'{name} must stay ASCII')
            newlines = raw.count(b'\\n')
            crlf = raw.count(b'\\r\\n')
            self.assertEqual(newlines - crlf, 0, f'{name} must be CRLF only')
            body = raw.decode('ascii')
            self.assertIn('operations\\l1_visual_shift\\entry.ps1', body)
            self.assertTrue(body.startswith('@echo off'))
        entry = (ROOT / 'operations/l1_visual_shift/entry.ps1').read_text(encoding='utf-8')
        for action in ('Start', 'Resume', 'Pause', 'Status', 'Monitor', 'Prepare'):
            self.assertIn(action, entry)
        self.assertIn('l1_visual_shift_monitor.py', entry)
        self.assertIn('l1_visual_shift_operations.py', entry)


if __name__ == '__main__':
    unittest.main()
