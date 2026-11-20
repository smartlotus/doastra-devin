"""CPU tests for the G05 protocol document and the normalization contract.

No GPU, no teacher weights, no MuJoCo: this file pins the *contract* - field
completeness, the fail-closed validation rules, digest stability and the exact
normalization arithmetic (which was verified against the real teacher
preprocessor separately, with max absolute difference 0.0).
"""
from __future__ import annotations

import copy
import json
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from research.deployment_efficiency import g05_protocol as protocol_mod  # noqa: E402
from research.deployment_efficiency.g05_contract import (  # noqa: E402
    EPS,
    NormalizationContract,
)

FROZEN = ROOT / 'reports/deployment_direction_20261003/G05_PROTOCOL.json'


def contract_document():
    return {
        'source': 'teacher_preprocessor',
        'eps': 1e-8,
        'modes': {'VISUAL': 'MEAN_STD', 'STATE': 'MIN_MAX', 'ACTION': 'MIN_MAX'},
        'apply_once': True,
        'stats': {
            'images': {
                'cam_top': {'mean': [0.5, 0.25, 0.75], 'std': [0.125, 0.25, 0.5]},
                'cam_side': {'mean': [0.1, 0.2, 0.3], 'std': [0.05, 0.05, 0.05]},
            },
            'state': {'min': [-1.0] * 5, 'max': [1.0] * 5},
            'action': {'min': [0.0, -0.5], 'max': [0.5, 0.5]},
        },
    }


class ContractMathTests(unittest.TestCase):
    """The contract arithmetic must equal the LeRobot normalizer arithmetic."""

    def setUp(self):
        self.contract = NormalizationContract(contract_document())

    def test_image_mean_std_matches_lerobot_formula(self):
        import torch
        tensor = torch.zeros((1, 3, 1, 1))
        out = self.contract.normalize_images('cam_top', tensor)
        expected = -torch.tensor([0.5, 0.25, 0.75]).view(3, 1, 1) / (
            torch.tensor([0.125, 0.25, 0.5]).view(3, 1, 1) + EPS)
        self.assertTrue(torch.allclose(out, expected))

    def test_min_max_state_maps_bounds_to_minus_one_and_one(self):
        import torch
        low = torch.full((1, 5), -1.0)
        high = torch.full((1, 5), 1.0)
        self.assertTrue(torch.allclose(self.contract.normalize_state(low),
                                       torch.full((1, 5), -1.0)))
        self.assertTrue(torch.allclose(self.contract.normalize_state(high),
                                       torch.full((1, 5), 1.0)))

    def test_zero_range_denominator_uses_eps(self):
        document = contract_document()
        document['stats']['state']['min'] = [0.3] * 5
        document['stats']['state']['max'] = [0.3] * 5
        contract = NormalizationContract(document)
        import torch
        out = contract.normalize_state(torch.full((1, 5), 0.3))
        self.assertTrue(torch.allclose(out, torch.full((1, 5), -1.0)))

    def test_action_round_trip(self):
        import torch
        physical = torch.tensor([[0.07234325, -0.14542314], [0.42626581, 0.15055087]])
        normalized = self.contract.normalize_action(physical)
        restored = self.contract.unnormalize_action(normalized)
        self.assertTrue(torch.allclose(physical, restored, atol=1e-6))

    def test_apply_once_is_required(self):
        document = contract_document()
        document['apply_once'] = False
        with self.assertRaises(ValueError):
            NormalizationContract(document)

    def test_unregistered_mapping_rejects(self):
        document = contract_document()
        document['modes'] = {'VISUAL': 'MEAN_STD', 'STATE': 'MEAN_STD', 'ACTION': 'MIN_MAX'}
        with self.assertRaises(ValueError):
            NormalizationContract(document)

    def test_missing_camera_rejects(self):
        document = contract_document()
        document['stats']['images'].pop('cam_side')
        with self.assertRaises(ValueError):
            NormalizationContract(document)


class FrozenProtocolTests(unittest.TestCase):
    """The frozen G05 protocol validates, digests stably and rejects drift."""

    @classmethod
    def setUpClass(cls):
        if not FROZEN.is_file():
            raise unittest.SkipTest(f'{FROZEN} not built yet')
        cls.document = protocol_mod.load_protocol(FROZEN)

    def test_digest_is_stable_and_canonical(self):
        again = json.loads(FROZEN.read_text(encoding='utf-8-sig'))
        self.assertEqual(protocol_mod.protocol_digest(self.document),
                         protocol_mod.protocol_digest(again))
        reordered = {key: self.document[key] for key in reversed(list(self.document))}
        self.assertEqual(protocol_mod.protocol_digest(self.document),
                         protocol_mod.protocol_digest(reordered))

    def test_rebuilding_the_protocol_reproduces_the_same_digest(self):
        """The identity must not depend on the process's hash seed.

        A frozenset of strings iterates in a PYTHONHASHSEED-dependent order. If any
        set reached the document, two independent processes rebuilding from the same
        inputs would disagree on the digest and an auditor could not reproduce the
        identity the protocol claims to bind.
        """
        import subprocess
        import sys as _sys
        script = (
            'import json, sys; sys.path.insert(0, %r);'
            'from research.deployment_efficiency import g05_protocol as p;'
            "d = p.build_g05_protocol(created_utc='2026-01-01T00:00:00Z',"
            " gates_frozen_utc='2026-01-01T00:00:00Z');"
            'print(json.dumps({"digest": p.protocol_digest(d),'
            ' "conditions": d["evaluation"]["conditions"]}))' % str(ROOT)
        )
        seen = []
        for seed in ('0', '1', '12345'):
            env = dict(os.environ, PYTHONHASHSEED=seed, PYTHONDONTWRITEBYTECODE='1')
            out = subprocess.run([_sys.executable, '-B', '-c', script],
                                 capture_output=True, text=True, env=env, cwd=str(ROOT))
            self.assertEqual(out.returncode, 0, out.stderr[-500:])
            seen.append(json.loads(out.stdout))
        digests = {entry['digest'] for entry in seen}
        orders = {tuple(entry['conditions']) for entry in seen}
        self.assertEqual(len(digests), 1,
                         f'the protocol digest is not reproducible: {digests}')
        self.assertEqual(orders, {protocol_mod.CONDITION_ORDER},
                         f'condition order is not stable: {orders}')

    def test_information_contract_matches_the_teacher(self):
        info = self.document['information_contract']
        teacher = self.document['teacher']
        self.assertEqual(info['n_obs_steps'], 2)
        self.assertEqual(info['n_obs_steps'], teacher['n_obs_steps'])
        self.assertEqual(info['horizon'], 16)
        self.assertEqual(info['executed_chunk_length'], 6)
        self.assertEqual(info['state_dim'], teacher['state_dim'])
        self.assertEqual(info['n_cameras'], teacher['n_cameras'])

    def test_teacher_is_frozen_and_pinned(self):
        self.assertFalse(self.document['teacher']['requires_grad'])
        self.assertIn('model.safetensors', self.document['teacher']['files'])
        self.assertTrue(self.document['teacher']['weights_sha256'])

    def test_budgets_are_the_registered_lightweight_targets(self):
        student = self.document['student']
        self.assertEqual(student['parameter_count_max'], 60_000_000)
        self.assertEqual(student['weights_bytes_max'], 256 * 1024 * 1024)
        self.assertEqual(student['latency_p95_ms_max'], 50.0)
        self.assertEqual(student['peak_vram_bytes_max'], 1024 ** 3)
        quality = self.document['admission']['gates']['quality']
        self.assertEqual(quality['home_min'], 0.75)
        self.assertEqual(quality['shifted_macro_min'], 0.65)
        self.assertEqual(quality['min_condition_min'], 0.50)

    def test_execution_is_never_self_authorized(self):
        self.assertFalse(self.document['budget']['execution_enabled'])
        self.assertFalse(self.document['admission']['execution_enabled'])

    def test_claims_do_not_assert_onedp_reproduction(self):
        claims = self.document['claims']
        self.assertFalse(claims['is_onedp_reproduction'])
        self.assertFalse(claims['distribution_matching'])
        self.assertIn('fixed_target', claims['cache_character'].replace('-', '_'))

    def test_two_seeds_only(self):
        self.assertEqual(len(self.document['training']['seeds']), 2)
        candidates = self.document['evaluation']['roles']['candidates']
        self.assertEqual(len(candidates), 4)
        self.assertEqual(sorted(candidates),
                         sorted(['BC_ONLY_seed5101', 'BC_ONLY_seed5102',
                                 'DISTILLED_seed5101', 'DISTILLED_seed5102']))

    def test_source_closure_entries_exist(self):
        for name, value in self.document['source_closure'].items():
            self.assertTrue((ROOT / name).is_file(), name)
            self.assertEqual(len(value), 64)


class ValidationRejectsTests(unittest.TestCase):
    """Fail-closed validation: every registered invariant rejects drift."""

    @classmethod
    def setUpClass(cls):
        if not FROZEN.is_file():
            raise unittest.SkipTest(f'{FROZEN} not built yet')
        cls.document = protocol_mod.load_protocol(FROZEN)

    def mutate(self, path, value):
        document = copy.deepcopy(self.document)
        node = document
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value
        with self.assertRaises(ValueError, msg=f'{path} should reject {value!r}'):
            protocol_mod.validate_protocol(document)

    def test_unknown_field_rejects(self):
        document = copy.deepcopy(self.document)
        document['surprise'] = 1
        with self.assertRaises(ValueError):
            protocol_mod.validate_protocol(document)

    def test_missing_field_rejects(self):
        document = copy.deepcopy(self.document)
        document.pop('normalization')
        with self.assertRaises(ValueError):
            protocol_mod.validate_protocol(document)

    def test_one_frame_student_rejects(self):
        self.mutate(['information_contract', 'n_obs_steps'], 1)

    def test_teacher_may_not_be_wider_than_student(self):
        self.mutate(['teacher', 'n_obs_steps'], 4)

    def test_trainable_teacher_rejects(self):
        self.mutate(['teacher', 'requires_grad'], True)

    def test_ground_truth_features_reject(self):
        self.mutate(['teacher', 'uses_ground_truth_features'], True)

    def test_three_seeds_reject(self):
        self.mutate(['training', 'seeds'], [5101, 5102, 5103])

    def test_amp_rejects(self):
        self.mutate(['training', 'amp'], True)

    def test_alpha_sum_must_be_one(self):
        self.mutate(['training', 'arms', 'DISTILLED', 'alpha_teacher'], 0.7)

    def test_bc_only_may_not_use_teacher(self):
        self.mutate(['training', 'arms', 'BC_ONLY', 'loss'], 'weighted_smooth_l1')

    def test_quality_gate_cannot_exceed_registered_ceiling(self):
        self.mutate(['admission', 'gates', 'quality', 'home_min'], 0.9)

    def test_parameter_budget_cannot_exceed_60m(self):
        self.mutate(['student', 'parameter_count_max'], 70_000_000)

    def test_latency_budget_cannot_exceed_50ms(self):
        self.mutate(['student', 'latency_p95_ms_max'], 60.0)

    def test_self_authorizing_budget_rejects(self):
        self.mutate(['budget', 'execution_enabled'], True)

    def test_evaluation_role_must_list_every_pair(self):
        self.mutate(['evaluation', 'roles', 'candidates'], ['BC_ONLY_seed5101'])

    def test_reset_window_must_not_reuse_g04(self):
        self.mutate(['evaluation', 'reset_window', 'env_reset_base'], 20261101)

    def test_cache_must_be_train_only(self):
        self.mutate(['cache', 'train_split_only'], False)

    def test_cache_seed_rule_is_frozen(self):
        self.mutate(['cache', 'per_window_seed'], 'python_random(window_id)')

    def test_padding_rule_is_frozen(self):
        self.mutate(['cache', 'padding_rule'], 'zero_pad')

    def test_hot_edit_prohibition_is_frozen(self):
        self.mutate(['prohibitions', 'no_hot_edit_during_run'], False)

    def test_gate_change_after_result_prohibition_is_frozen(self):
        self.mutate(['prohibitions', 'no_threshold_change_after_first_result'], False)

    def test_digest_changes_when_a_gate_changes(self):
        document = copy.deepcopy(self.document)
        document['admission']['gates']['quality']['home_min'] = 0.74
        self.assertNotEqual(protocol_mod.protocol_digest(document),
                            protocol_mod.protocol_digest(self.document))


if __name__ == '__main__':
    unittest.main()
