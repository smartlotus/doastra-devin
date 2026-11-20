"""Synthetic boundary and static orchestration tests, never real model/provider."""
import ast
import json
from pathlib import Path
import tempfile
import time
import unittest
from admission import Boundary,native_comparison


class SyntheticOnly(unittest.TestCase):
    def test_synthetic_phase_transition_retains_pause_and_unknown(self):
        from research.pi0_modelscope_formal_20261028.adapter import after_training
        self.assertEqual(after_training(dict(status='TRAINING250_DURABLE',step=250)),'CANDIDATE12')
        self.assertEqual(after_training(dict(status='PAUSED_DURABLE',step=125)),'PAUSED_NO_CANDIDATE')
        for saved in (dict(status='TRAINING250_DURABLE',step=249),dict(status='UNKNOWN',step=250)):
            with self.assertRaises(ValueError): after_training(saved)

    def test_exact_native_build_drift_refused(self):
        old=dict(python='3.13.16 exact original build',versions={'mujoco':'3.3.7'},mujoco_library_sha256='fixture')
        actual=dict(old,platform='linux',MUJOCO_GL='osmesa',PYOPENGL_PLATFORM='osmesa')
        self.assertEqual(native_comparison(old,actual)['status'],'NATIVE_PRECOMPUTE_COMPATIBLE_NOT_QUALIFIED')
        actual['python']='3.12 AMD image'
        result=native_comparison(old,actual)
        self.assertEqual(result['status'],'NATIVE_PRECOMPUTE_INCOMPATIBLE')
        self.assertEqual(result['native_calls'],0)

    def test_original_session_and_credential_minimum_stop(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temp:
            root=Path(temp);(root/'.private').mkdir();now=time.time()
            (root/'.private/access.json').write_text(json.dumps({'expires_at_epoch':now+3000}))
            bound=Boundary(root,dict(session_start_epoch=now-600,deadline_epoch=now+5000,closeout_reserve_seconds=1200))
            self.assertAlmostEqual(bound.deadline(),now+1800,places=3)
            self.assertFalse(bound.stop_requested())
            (root/'STOP').write_text('synthetic scope')
            self.assertTrue(bound.stop_requested())

    def test_production_composes_exact_original_engine(self):
        tree=ast.parse((Path(__file__).parent/'adapter.py').read_text())
        imports=[n.module for n in ast.walk(tree) if isinstance(n,ast.ImportFrom)]
        self.assertIn('research.pi0_min_train_20261021.science_train_v1.engine',imports)
        self.assertIn('research.pi0_min_train_20261021.storage',imports)
        self.assertIn('research.pi0_min_train_20261021.platform_v1.phase',imports)
        calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)]
        training=[n for n in calls if n.func.id=='train']
        self.assertEqual(len(training),1)
        self.assertFalse(any(k.arg=='resume' for k in training[0].keywords))


if __name__=='__main__': unittest.main()
