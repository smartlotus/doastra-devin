"""Exercise the actual main('new') branch before any paid request can occur."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace as NS
import unittest
import uuid
from unittest.mock import patch


@unittest.skipUnless(sys.platform=='linux','Uses installed SDK and real Linux creation identity')
class ProductionEntryTests(unittest.TestCase):
    def run_entry(self,module_name,allocation_module,expect_shadow=False):
        import importlib
        cli=importlib.import_module(module_name);allocation=importlib.import_module(allocation_module)
        import colab_cli.cli as upstream
        binding_module=importlib.import_module('extensions.can_r2.c4_local_binding_r1' if module_name.endswith('_r1') else 'extensions.can_r2.c4_local_binding')
        with tempfile.TemporaryDirectory() as folder:
            r=Path(folder);(r/'private').mkdir();events=[]
            grant=dict(status='PUBLIC_COORDINATOR_GRANTED_CAN_C4_LOCAL_PREREQUISITE',owner_chat=cli.OWNER,cpu_vms=1,gpu_vms=0,max_lease_seconds=1800,automatic_replacement=0,allocation_not_after_epoch=time.time()+60,original_account_baseline=195.77,shared_account_cap=2,package_account_baseline=194.84158770278182,package_shared_account_cap=.20,t0_receipt_sha256='fixture-t0')
            raw=json.dumps(grant).encode();(r/'RESOURCE_GRANT.json').write_bytes(raw);storage=dict(t0_sha256='fixture-t0')
            contract=dict(job='CAN_C4_LOCAL_PREREQUISITE_V1',status='FROZEN_CAN_C4_LOCAL_PREREQUISITE',resource_grant_sha256=hashlib.sha256(raw).hexdigest(),storage=storage,auxiliary_files={},local_sources={})
            (r/'CPU_PREPARATION_CONTRACT.json').write_text(json.dumps(contract))
            class Store:
                value=None
                def get(self,name):return self.value
                def add(self,value):events.append('private-store');self.value=value
            class Client:
                calls=0
                def get_consumption_user_info(self):return NS(paid_compute_units_balance=grant['package_account_baseline'])
                def list_assignments(self):return []
                def assign(self,nbh,**kwargs):
                    events.append('real-assign-boundary-fixture');self.calls+=1
                    return NS(endpoint='fixture-own-created',runtime_proxy_info=NS(token='not-a-real-token',url='https://fixture.invalid',expires_at=lambda:datetime.datetime.now(datetime.timezone.utc)))
            state=NS(client=Client(),store=Store())
            def guard(*args):
                events.append('guard-before-assign')
                (r/'DEADLINE_OWNER.json').write_text(json.dumps(dict(pid=os.getpid(),start_ticks=allocation.ticks(os.getpid()))))
            def official_main():state.client.assign(uuid.uuid4(),variant='DEFAULT',accelerator='NONE',shape=None)
            with patch.object(cli,'REPORT',r),patch.object(cli.base,'PRIVATE',r/'private'),patch.object(cli,'configure',return_value=state),patch.object(cli.sys,'argv',['cli','new','-s',cli.SESSION]),patch.object(binding_module,'load_binding',return_value=(storage,{})),patch.object(allocation,'ensure_guard',guard),patch.object(upstream,'main',official_main):
                if expect_shadow:
                    with self.assertRaises(UnboundLocalError):cli.main()
                else:cli.main()
            if expect_shadow:
                self.assertEqual(state.client.calls,0);self.assertFalse((r/'ALLOCATION_REQUEST.json').exists())
            else:
                self.assertEqual(state.client.calls,1);self.assertTrue((r/'CPU_BINDING.json').exists());self.assertEqual(events[0],'guard-before-assign');self.assertEqual(events[1],'real-assign-boundary-fixture')
                self.assertEqual(json.loads((r/'ALLOCATION_REQUEST.json').read_text())['max_lease_seconds'],1800)

    def test_counterexample_reproduces_original_preassign_shadow(self):
        self.run_entry('extensions.can_r2.c4_local_cli','extensions.can_r2.c4_allocation',True)

    def test_repaired_production_main_runs_cost_intent_guard_assign_and_binding(self):
        self.run_entry('extensions.can_r2.c4_local_cli_r1','extensions.can_r2.c4_allocation_r1')

    def test_reconciliation_error_branch_uses_own_save_alias(self):
        from extensions.can_r2 import c4_local_cli_r1 as cli
        from extensions.can_r2 import c4_allocation_r1 as allocation
        with tempfile.TemporaryDirectory() as folder:
            r=Path(folder);(r/'ALLOCATION_REQUEST.json').write_text(json.dumps(dict(epoch=time.time())))
            with patch.object(cli,'REPORT',r),patch.object(cli,'configure',return_value=NS()),patch.object(cli.sys,'argv',['cli','reconcile-allocation']),patch.object(allocation,'reconcile',side_effect=OSError('fixture network error')):
                with self.assertRaises(SystemExit) as error:cli.main()
            self.assertEqual(error.exception.code,3);self.assertEqual(json.loads((r/'ALLOCATION_UNKNOWN.json').read_text())['status'],'ALLOCATION_UNKNOWN_NO_REPLAY')


if __name__=='__main__':unittest.main()
