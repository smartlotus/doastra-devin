import unittest
import tempfile
import json
import hashlib
from pathlib import Path
from extensions.can_r2.cost_admission import check_shared_budget,shared_cost_policy,preparation_contract_path


class CostAdmissionTests(unittest.TestCase):
    def test_observed_shared_decrease_refuses_original_ceiling(self):
        with self.assertRaisesRegex(ValueError, 'already reached'):
            check_shared_budget(195.77, 195.51, .25)

    def test_exact_ceiling_and_invalid_data_refuse(self):
        with self.assertRaises(ValueError):check_shared_budget(2., 1.75, .25)
        for args in ((2., float('nan'), .25), (2., 1., 0.), (2., -1., .25),
                     (2., True, .25)):
            with self.assertRaises(ValueError):check_shared_budget(*args)

    def test_remaining_budget_does_not_reset_original_baseline(self):
        state = check_shared_budget(195.77, 195.75, .25)
        self.assertAlmostEqual(state['shared_decrease'], .02)
        self.assertAlmostEqual(state['remaining'], .23)
        self.assertEqual(state['own_endpoint_fee'], 'UNKNOWN')

    def test_hash_bound_amendment_changes_only_ceiling(self):
        with tempfile.TemporaryDirectory() as folder:
            r=Path(folder)
            (r/'RESOURCE_AUTHORIZATION.json').write_text(json.dumps(dict(
                owner_chat='fixture',account_balance_before_allocation=195.77,
                combined_v1_v2_cu_cap=.25)))
            (r/'CPU_PREPARATION_CONTRACT.json').write_text('{}')
            digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
            authority=dict(status='USER_AUTHORIZED_SHARED_CU_CAP_2_ORIGINAL_BASELINE_19577',
                           owner_chat='fixture',original_baseline=195.77,shared_cu_cap=2.,
                           original_resource_authorization_sha256=digest(r/'RESOURCE_AUTHORIZATION.json'))
            (r/'COST_AUTHORIZATION.json').write_text(json.dumps(authority))
            c=dict(cost_amendment=dict(authority_sha256=digest(r/'COST_AUTHORIZATION.json'),
                                      parent_contract_sha256=digest(r/'CPU_PREPARATION_CONTRACT.json'),
                                      shared_cu_cap=2.))
            self.assertEqual(shared_cost_policy(r,{}),dict(baseline=195.77,cap=.25))
            self.assertEqual(shared_cost_policy(r,c),dict(baseline=195.77,cap=2.))
            check_shared_budget(**dict(baseline=195.77,current_balance=195.,cap=2.))
            self.assertEqual(preparation_contract_path(r).name,'CPU_PREPARATION_CONTRACT.json')
            (r/'CPU_PREPARATION_CONTRACT_COST_R1.json').write_text(json.dumps(c))
            self.assertEqual(preparation_contract_path(r).name,'CPU_PREPARATION_CONTRACT_COST_R1.json')
            (r/'COST_AUTHORIZATION.json').write_text(json.dumps(dict(authority,original_baseline=195.)))
            with self.assertRaises(ValueError):shared_cost_policy(r,c)


if __name__ == '__main__':unittest.main(verbosity=2)
