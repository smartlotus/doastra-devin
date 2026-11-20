"""New read-observer regression; all scripts below are synthetic, no VM/API."""
from pathlib import Path
import json
import sys
import tempfile
import time
import unittest

from scripts.colab_cli_20261020.m2_v2 import budget_probe as p
from scripts.colab_cli_20261020.m2_v2 import m2_control as control
from scripts.colab_cli_20261020.m2_v2.m2_common import PRECISION,cost_decision


class ResourceTests(unittest.TestCase):
    def test_cumulative_and_original_absolute_deadline_not_reset(self):
        c=dict(prior_lease_seconds=492.9603886604309,maximum_lease_seconds=13907,
               cumulative_lease_cap_seconds=14400,original_hard_deadline=1792595032.5427234)
        self.assertEqual(control.runtime_deadline(1792582000,c),c['original_hard_deadline'])
        self.assertLessEqual(control.runtime_deadline(1792580000,c)-1792580000+492.9603886604309,14400)
        with self.assertRaises(ValueError):control.runtime_deadline(1792582000,dict(c,maximum_lease_seconds=14400))


@unittest.skipUnless(sys.platform=='linux','Process-group read budgets execute in WSL')
class ProbeTests(unittest.TestCase):
    def run_probe(self,mode):
        with tempfile.TemporaryDirectory(prefix='m2_budget_v2_',dir=p.ROOT/'.runtime') as directory:
            d=Path(directory);script=d/'read.py';counter=d/'count'
            script.write_text("""import json,sys,time
from pathlib import Path
path=Path(sys.argv[1]);n=int(path.read_text())+1 if path.exists() else 1;path.write_text(str(n))
mode=sys.argv[2]
if mode=='bothfail' or (mode=='recover' and n==1):
 print('INTENTIONAL_READ_ONLY_EXIT_7',file=sys.stderr);raise SystemExit(7)
value=dict(status='EXACT_OFFICIAL_BUDGET_SAMPLE',precision_source='get_consumption_user_info.paid_compute_units_balance',balance=195.0 if mode=='credit' else 194.84,account_total_rate_cu_hour=.08,sample_epoch=time.time())
if mode=='stale':value['sample_epoch']-=100
if mode=='precision':value['precision_source']='DISPLAY_TWO_DECIMALS'
print(json.dumps(value))
""")
            error=None;value=None;started=time.monotonic()
            try:value=p.probe([sys.executable,'-B',str(script),str(counter),mode],d/'capture',d/'trace.json')
            except RuntimeError as exc:error=type(exc).__name__
            trace=json.loads((d/'trace.json').read_text())
            return value,error,int(counter.read_text()),trace,time.monotonic()-started

    def test_actual_nonzero_then_fresh_success_total_two(self):
        value,error,count,trace,elapsed=self.run_probe('recover')
        self.assertIsNone(error);self.assertEqual(count,2);self.assertEqual(trace['attempts'][0]['exit_code'],7)
        self.assertEqual(value['precision_source'],PRECISION);self.assertLess(elapsed,45)

    def test_both_failed_never_third(self):
        value,error,count,trace,_=self.run_probe('bothfail')
        self.assertIsNone(value);self.assertEqual(count,2);self.assertIsNotNone(error)
        self.assertIn('INTENTIONAL_READ_ONLY_EXIT_7',trace['attempts'][0]['safe_stderr'])

    def test_stale_and_invalid_precision_are_not_used(self):
        for mode in ('stale','precision'):
            value,error,count,_,_=self.run_probe(mode)
            self.assertIsNone(value);self.assertEqual(count,2);self.assertIsNotNone(error)

    def test_real_credit_is_valid_sample_one_read_then_policy_stop(self):
        value,error,count,_,_=self.run_probe('credit')
        self.assertIsNone(error);self.assertEqual(count,1)
        self.assertEqual(cost_decision(value,'194.8468034875377',time.time())['reason'],
                         'REAL_CREDIT_RECONCILIATION_REQUIRED')


if __name__=='__main__':unittest.main()
