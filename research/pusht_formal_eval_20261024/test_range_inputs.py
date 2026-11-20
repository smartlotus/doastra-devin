"""Exercise evaluation adapter with the real frozen transport and local HTTP."""
import importlib.util
from pathlib import Path
from unittest.mock import patch
from research.test_b1_range_restore_20261024 import RangeTests
from .range_inputs import restore_input


class EvaluationRangeTests(RangeTests):
    def run_restore(self, name='out'):
        source=Path(__file__).resolve().parents[2]/'.runtime/formal_eval_20261024/actual_four_models001/runtime_assets/drive_transport.py'
        spec=importlib.util.spec_from_file_location('eval_test_transport',source)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        api=module.DriveAPI.__new__(module.DriveAPI)
        api.request=self.objects.api.request
        with patch.object(module,'API',self.objects.module.API), patch(
                'research.pusht_formal_eval_20261024.range_inputs.restore') as invoke:
            from research.b1_range_restore_20261024 import restore
            invoke.side_effect=lambda ref,target,objects,boundary,bounded: restore(
                ref,target,objects,boundary,bounded,range_bytes=1024)
            return restore_input(self.reference,self.root/name,api,self.boundary,self.bounded)
