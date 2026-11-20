"""Validate cross-shard identity and cost/denominator contracts without a provider."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'research/ab_a'))
import freeze_a03_matrix as freeze
import operate_a03_matrix as operator


def fixture():
    roots = [dict(root_id=f'r{i}', reset_seed=100+i, condition='home',
        physical_root_sha256=f'{i:064x}', initial_observation_sha256='b'*64,
        initial_rgb_sha256={'camera': 'c'*64}, initial_success=True) for i in range(24)]
    units = [dict(unit_id=f'u{i}', root_id=f'r{i//12}', head=6101+(i//6)%2,
        arm=freeze.ARMS[i%6], order=i, query_seed=1, shadow_seed=2, lag_seed=3) for i in range(72)]
    episodes = [dict(unit, status='INVALID_INITIAL', controls=0, policy_queries=0, shadow_queries=0)
                for unit in units]
    counts = dict(controls=0, physics_steps=0, resets=96, renders=96, restores=0,
                  active_queries=0, shadow_queries=0, optimizer_updates=0)
    spec = dict(run_id=operator.RUN_ID, binding='bound', contract_id='contract', roots=roots,
        units=units, forbidden_root_sha256=[], limits=counts.copy(), expected_roots=freeze.root_signatures(roots))
    result = dict(run_id=operator.RUN_ID, binding='bound', contract_id='contract', shard=1,
        status=operator.PASS, a03_open=False, automatic_replay=False, failure=None,
        counts=dict(run_id=operator.RUN_ID, binding='bound', pending=None, counts=counts),
        units_planned=72, units_attempted=72, roots=copy.deepcopy(roots), episodes=episodes,
        shadow_parity=[dict(equal=True, h6_active_sha256='d'*64, shadow_active_sha256='d'*64) for _ in range(12)])
    return spec, result


class ContractTests(unittest.TestCase):
    def test_complete_costs_and_root_signatures_accept(self):
        spec, result = fixture()
        operator.validate_storage_result(result, spec)

    def test_changed_pixels_or_physics_reject_even_with_unique_roots(self):
        for field in ('physical_root_sha256', 'initial_observation_sha256'):
            spec, result = fixture()
            result['roots'][0][field] = 'e'*64
            with self.assertRaises(ValueError):
                operator.validate_storage_result(result, spec)

    def test_missing_or_reordered_units_are_not_complete(self):
        spec, result = fixture()
        result['episodes'][0], result['episodes'][1] = result['episodes'][1], result['episodes'][0]
        with self.assertRaises(ValueError):
            operator.validate_storage_result(result, spec)

    def test_unknown_storage_is_retained_but_cannot_be_computed(self):
        spec, result = fixture()
        result['episodes'][0]['status'] = 'TECHNICAL_UNKNOWN'
        result['episodes'][0]['controls'] = None
        result['counts']['pending'] = 'u0:0:native'
        result['status'] = 'A03_MECHANISM_SHARD_INCOMPLETE'
        operator.validate_storage_result(result, spec)
        result['status'] = operator.PASS
        with self.assertRaises(ValueError):
            operator.validate_storage_result(result, spec)

    def test_later_shard_requires_prior_full_byte_acceptance(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(freeze.runtime, 'ROOT', Path(directory)):
            with self.assertRaises(FileNotFoundError):
                freeze.preceding_roots({'contract_id': 'contract'}, 2)
            _, result = fixture()
            prior = Path(directory)/'ab_a_a03_mechanism_20261111_001/ci_publisher'
            prior.mkdir(parents=True)
            accepted = dict(status=operator.PASS, result=result,
                            archive=dict(provider_readback='FULL_BYTE_SHA256_PASS'))
            (prior/'ACCEPTANCE.json').write_text(json.dumps(accepted))
            self.assertEqual(freeze.preceding_roots({'contract_id': 'contract'}, 2),
                             freeze.root_signatures(result['roots']))
            accepted['archive']['provider_readback'] = 'METADATA_ONLY'
            (prior/'ACCEPTANCE.json').write_text(json.dumps(accepted))
            with self.assertRaises(ValueError):
                freeze.preceding_roots({'contract_id': 'contract'}, 2)


if __name__ == '__main__':
    unittest.main()
