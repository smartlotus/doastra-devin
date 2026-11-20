"""Actual precision-boundary regression, without account requests or a VM."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
from extensions.can_r2 import jit_factorial_cli_v2 as cli
from extensions.can_r2.jit_factorial_deadline_v2 import qualified_budget_sample


class PrecisionTests(unittest.TestCase):
    def setUp(self):
        self.grant=dict(original_account_baseline=195.77,shared_account_cap=2,package_account_baseline=194.90614979833947,package_shared_account_cap=.15)

    def sample(self,value):return dict(precision_source=cli.PRECISION_SOURCE,balance=value)

    def test_actual_precision_baseline_never_uses_two_decimal_display(self):
        self.assertGreater(float(format(self.grant['package_account_baseline'],'.2f')),self.grant['package_account_baseline'])
        exact=json.loads(json.dumps(self.sample(self.grant['package_account_baseline'])))
        self.assertEqual(cli.budget_decision(self.grant,exact)['decision'],'ADMIT')
        with self.assertRaises(ValueError):cli.budget_decision(self.grant,dict(display='194.91',balance=194.91))

    def test_actual_cumulative_cap_boundary_stops(self):
        result=cli.budget_decision(self.grant,self.sample(194.75614979833947))
        self.assertEqual(result['reason'],'C2_CUMULATIVE_SHARED_CAP_REACHED')
        with self.assertRaises(ValueError):cli.cost_check(self.grant,194.75614979833947)

    def test_actual_credit_has_distinct_reason_and_never_refunds_prior_cost(self):
        result=cli.budget_decision(self.grant,self.sample(194.91614979833947))
        self.assertEqual(result['reason'],'REAL_CREDIT_RECONCILIATION_REQUIRED')
        self.assertTrue(result['prior_attempt_costs_preserved'])
        self.assertEqual(result['phase_baseline'],self.grant['package_account_baseline'])

    def test_missing_nonfinite_or_boolean_fields_are_refused(self):
        for bad in [{},dict(precision_source=cli.PRECISION_SOURCE),self.sample(float('nan')),self.sample(float('inf')),self.sample(True)]:
            with self.assertRaises((ValueError,KeyError)):cli.budget_decision(self.grant,bad)

    def test_network_error_produces_explicit_unavailable_not_admission(self):
        class Client:
            def get_consumption_user_info(self):raise OSError('fixture network failure')
        output=io.StringIO()
        with patch.object(cli.sys,'argv',['cli','budget-json']),patch.object(cli,'configure',return_value=NS(client=Client())),contextlib.redirect_stdout(output):
            with self.assertRaises(SystemExit) as caught:cli.main()
        self.assertEqual(caught.exception.code,3)
        result=json.loads(output.getvalue())
        self.assertEqual(result['status'],'BUDGET_SAMPLE_UNAVAILABLE');self.assertFalse(result['new_work_allowed'])

    def test_exact_official_field_crosses_cli_json_into_actual_deadline_guard(self):
        class Client:
            def get_consumption_user_info(inner):return NS(paid_compute_units_balance=self.grant['package_account_baseline'])
        output=io.StringIO()
        with tempfile.TemporaryDirectory() as folder:
            report=Path(folder);(report/'RESOURCE_GRANT.json').write_text(json.dumps(self.grant))
            with patch.object(cli.sys,'argv',['cli','budget-json']),patch.object(cli,'configure',return_value=NS(client=Client())),patch.object(cli,'REPORT',report),contextlib.redirect_stdout(output):cli.main()
        verdict,raw=qualified_budget_sample(NS(returncode=0,stdout=output.getvalue()),self.grant)
        self.assertEqual(raw['balance'],194.90614979833947);self.assertEqual(verdict['decision'],'ADMIT')

    def test_deadline_rejects_missing_nan_stale_and_network_samples(self):
        valid=dict(status='EXACT_OFFICIAL_BUDGET_SAMPLE',sample_epoch=time.time(),**self.sample(self.grant['package_account_baseline']))
        for data in [{},dict(valid,balance=float('nan')),dict(valid,sample_epoch=time.time()-100)]:
            with self.assertRaises((ValueError,KeyError)):qualified_budget_sample(NS(returncode=0,stdout=json.dumps(data)),self.grant)
        with self.assertRaises(ValueError):qualified_budget_sample(NS(returncode=1,stdout='network failure'),self.grant)


if __name__=='__main__':unittest.main()
