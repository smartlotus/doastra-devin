import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from .host_io import dispatch
from .test_continuation import ROOT, CONTRACT, MANIFEST
from research.pusht_formal_eval_20261024.ledger import read


class DispatchTests(unittest.TestCase):
    def test_exact_suffix_command_and_no_replay_after_unknown(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.runtime') as tmp:
            root=Path(tmp); run=root/'run'; private=root/'private'
            run.mkdir(); private.mkdir(); calls=[]
            def execute(code, timeout):
                calls.append(code)
                raise TimeoutError('fixture')
            runtime=SimpleNamespace(execute_code=execute)
            args=dict(contract=read(CONTRACT),manifest=read(MANIFEST),evidence_root=ROOT)
            context=dict(task_id='PUSHT-FORMAL-EVAL383-SUFFIX-20261024')
            dispatch(runtime,'/content/fixture',context,run,private,**args)
            self.assertIn('research.act_eval_suffix_20261024.outer_launcher',calls[0])
            self.assertNotIn('research.pusht_formal_eval_20261024.outer_launcher',calls[0])
            intent=read(run/'COMPUTE_DISPATCH_INTENT.json')
            self.assertEqual(intent['evaluation_episodes'],383)
            self.assertEqual(intent['original_denominator'],384)
            self.assertEqual(intent['historical_unknown'],1)
            self.assertFalse(read(run/'DISPATCH_RETURN_UNKNOWN.json')['reexec'])
            with self.assertRaises(FileExistsError):
                dispatch(runtime,'/content/fixture',context,run,private,**args)
            self.assertEqual(len(calls),1)

    def test_original_task_rejected_before_dispatch(self):
        runtime=SimpleNamespace(execute_code=lambda *a,**k:self.fail('must not dispatch'))
        with self.assertRaises(ValueError):
            dispatch(runtime,'/content/fixture',dict(task_id='PUSHT-FORMAL-EVAL384-20261024'),
                'unused','unused',contract=read(CONTRACT),manifest=read(MANIFEST),evidence_root=ROOT)
