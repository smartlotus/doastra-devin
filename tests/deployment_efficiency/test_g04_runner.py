"""CPU tests for the G04 runner and gate report.

Covers: the DDIM scheduler override applies the frozen steps and inherits the
teacher schedule (via an injected fake diffusers), the staged stop decision,
and the relative development gate math including NFE/coverage checks. Uses an
injected fake ``diffusers`` module - no GPU, no real weights.
"""
from __future__ import annotations

import json
import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from research.deployment_efficiency import g04_runner  # noqa: E402
from research.deployment_efficiency.g04_report import evaluate_gate  # noqa: E402


class FakeConfig(dict):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.keys_view = sorted(kwargs)

    def items(self):
        return super().items()


class FakeDDIMScheduler:
    def __init__(self, config, num_inference_steps=None):
        self.config = dict(config)
        if num_inference_steps is not None:
            self.config['num_inference_steps'] = num_inference_steps
        self.num_inference_steps = num_inference_steps

    @classmethod
    def from_config(cls, config, num_inference_steps=None):
        return cls(config, num_inference_steps=num_inference_steps)


def install_fake_diffusers():
    module = types.ModuleType('diffusers')
    module.DDIMScheduler = FakeDDIMScheduler
    sys.modules['diffusers'] = module


class FakePolicy:
    class diffusion:
        pass


class SchedulerOverrideTests(unittest.TestCase):
    def setUp(self):
        install_fake_diffusers()
        self.policy = FakePolicy()
        self.policy.diffusion.noise_scheduler = FakeDDIMScheduler(
            {'beta_schedule': 'squaredcos_cap_v2', 'prediction_type': 'epsilon',
             'num_train_timesteps': 100})
        self.policy.diffusion.num_inference_steps = 100

    def test_override_applies_frozen_steps_and_inherits_schedule(self):
        result = g04_runner.apply_scheduler_override(
            self.policy, {'class': 'DDIMScheduler', 'num_inference_steps': 10,
                          'eta': 0.0})
        self.assertTrue(result['applied'])
        self.assertEqual(result['num_inference_steps'], 10)
        self.assertEqual(result['inherited_beta_schedule'], 'squaredcos_cap_v2')
        self.assertEqual(result['inherited_prediction_type'], 'epsilon')
        self.assertIsInstance(self.policy.diffusion.noise_scheduler, FakeDDIMScheduler)
        self.assertEqual(self.policy.diffusion.num_inference_steps, 10)

    def test_no_override_is_identity(self):
        result = g04_runner.apply_scheduler_override(self.policy, None)
        self.assertFalse(result['applied'])
        self.assertEqual(self.policy.diffusion.num_inference_steps, 100)

    def test_unknown_scheduler_rejects(self):
        with self.assertRaises(ValueError):
            g04_runner.apply_scheduler_override(
                self.policy, {'class': 'DPMExtreme', 'num_inference_steps': 4})


def units_fixture(n_per_model=2, n_teacher=None, n_fast=None):
    units = []
    teacher_count = n_teacher if n_teacher is not None else n_per_model
    fast_count = n_fast if n_fast is not None else n_per_model
    for i in range(max(teacher_count, fast_count)):
        if i < teacher_count:
            units.append({'unit_id': f't{i}', 'model_id': 'teacher_ddpm100',
                          'condition': 'home', 'reset_seed': 1 + i,
                          'inference_seed': 1000001 + i, 'serving_variant': 'diffusion'})
        if i < fast_count:
            units.append({'unit_id': f'f{i}', 'model_id': 'fewstep_ddim10',
                          'condition': 'home', 'reset_seed': 1 + i,
                          'inference_seed': 1000001 + i, 'serving_variant': 'diffusion_ddim10'})
    return units


class StopDecisionTests(unittest.TestCase):
    def test_teacher_first_and_budget_bound(self):
        units = units_fixture()
        stop, state = g04_runner.quality_stop_decision(
            [], units, {'teacher_ddpm100': 1600.0, 'fewstep_ddim10': 160.0},
            remaining_s=100000.0)
        self.assertFalse(stop)
        self.assertEqual(state['decision'], 'CONTINUE_TEACHER_FIRST')
        stop, state = g04_runner.quality_stop_decision(
            [], units, {'teacher_ddpm100': 1600.0, 'fewstep_ddim10': 160.0},
            remaining_s=1.0)
        self.assertTrue(stop)
        self.assertEqual(state['decision'], 'STOP_TEACHER_INFEASIBLE')
        # teacher complete: the calibration window runs before the budget-bound branch
        units = units_fixture(n_teacher=2, n_fast=6)
        bodies = [{'unit_id': 't0', 'model_id': 'teacher_ddpm100', 'wall_s': 100.0},
                  {'unit_id': 't1', 'model_id': 'teacher_ddpm100', 'wall_s': 100.0}]
        stop, state = g04_runner.quality_stop_decision(
            bodies, units, {'teacher_ddpm100': 1600.0, 'fewstep_ddim10': 160.0},
            remaining_s=1.0)
        self.assertFalse(stop)
        self.assertEqual(state['decision'], 'CONTINUE_CALIBRATION')
        bodies = bodies + [{'unit_id': f'f{i}', 'model_id': 'fewstep_ddim10',
                            'wall_s': 40.0} for i in range(5)]
        stop, state = g04_runner.quality_stop_decision(
            bodies, units, {'teacher_ddpm100': 1600.0, 'fewstep_ddim10': 160.0},
            remaining_s=1.0)
        self.assertFalse(stop)
        self.assertEqual(state['decision'], 'CONTINUE_BUDGET_BOUND')
        self.assertFalse(state['feasible'])


def bodies_fixture(teacher_home, fast_home, teacher_n=25, fast_n=25):
    """Build per-model bodies: `teacher_home` successes out of teacher_n in home;
    the remaining conditions are filled to shifted macro 0.7 for both."""
    bodies = []

    def add(model, condition, success):
        bodies.append({'unit_id': f'{model}-{condition}-{len(bodies)}',
                       'model_id': model, 'condition': condition,
                       'reset_seed': len(bodies), 'wall_s': 1.0,
                       'success': success, 'kind': 'quality'})

    def block(model, home_successes, n):
        for i in range(n):
            add(model, 'home', i < home_successes)
        for cond in ('joint_x_m020', 'joint_x_p020', 'joint_y_m020', 'joint_y_p020'):
            for i in range(n):
                add(model, cond, i < 0.7 * n)

    block('teacher_ddpm100', teacher_home, teacher_n)
    block('fewstep_ddim10', fast_home, fast_n)
    return bodies


class GateTests(unittest.TestCase):
    def per_model(self, teacher_home, fast_home, teacher_n=25, fast_n=25):
        from research.deployment_efficiency.g04_report import rates_by_model
        return rates_by_model(bodies_fixture(teacher_home, fast_home,
                                             teacher_n=teacher_n, fast_n=fast_n))

    def latency(self, teacher_ms, fast_ms, fast_nfe=(10,)):
        return {'teacher_ddpm100': {'chunk_decision_ms': {'p50': teacher_ms},
                                    'nfe_per_measurement_observed': [100]},
                'fewstep_ddim10': {'chunk_decision_ms': {'p50': fast_ms},
                                   'nfe_per_measurement_observed': list(fast_nfe)}}

    def test_pass_when_quality_held_and_fast_enough(self):
        report = evaluate_gate(
            self.per_model(19, 19),
            self.latency(1650.0, 170.0),
            {'home_loss_max_pp': 5.0, 'shifted_macro_loss_max_pp': 5.0,
             'latency_speedup_min': 2.0}, expected_total_per_model=125)
        self.assertEqual(report['verdict'], 'FEWSTEP_GATE_PASS')
        self.assertLessEqual(abs(report['home_loss_pp']), 0.01)
        self.assertGreaterEqual(report['latency_speedup_x'], 9.0)

    def test_miss_on_quality_loss(self):
        report = evaluate_gate(
            self.per_model(19, 17),
            self.latency(1650.0, 170.0),
            {'home_loss_max_pp': 5.0, 'shifted_macro_loss_max_pp': 5.0,
             'latency_speedup_min': 2.0}, expected_total_per_model=125)
        self.assertEqual(report['verdict'], 'FEWSTEP_GATE_MISS')
        self.assertFalse(report['checks']['home_loss_within_gate'])

    def test_miss_on_wrong_nfe(self):
        report = evaluate_gate(
            self.per_model(19, 19),
            self.latency(1650.0, 170.0, fast_nfe=(37,)),
            {'home_loss_max_pp': 5.0, 'shifted_macro_loss_max_pp': 5.0,
             'latency_speedup_min': 2.0}, expected_total_per_model=125)
        self.assertEqual(report['verdict'], 'FEWSTEP_GATE_MISS')
        self.assertFalse(report['checks']['fast_nfe_is_frozen_steps'])

    def test_miss_on_insufficient_speedup(self):
        report = evaluate_gate(
            self.per_model(19, 19),
            self.latency(1650.0, 1200.0),
            {'home_loss_max_pp': 5.0, 'shifted_macro_loss_max_pp': 5.0,
             'latency_speedup_min': 2.0}, expected_total_per_model=125)
        self.assertEqual(report['verdict'], 'FEWSTEP_GATE_MISS')
        self.assertFalse(report['checks']['latency_speedup_at_least_2x'])

    def test_incomplete_coverage_never_passes(self):
        report = evaluate_gate(
            self.per_model(19, 19, fast_n=20),
            self.latency(1650.0, 170.0),
            {'home_loss_max_pp': 5.0, 'shifted_macro_loss_max_pp': 5.0,
             'latency_speedup_min': 2.0}, expected_total_per_model=125)
        self.assertEqual(report['verdict'], 'FEWSTEP_GATE_MISS')
        self.assertFalse(report['checks']['coverage_complete'])


if __name__ == '__main__':
    unittest.main()
