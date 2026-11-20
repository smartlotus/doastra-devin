import importlib
import json
import tempfile
from pathlib import Path
import unittest
import numpy as np

probe = importlib.import_module('research.recovery_path_fit')


class Tick:
    def tick(self): pass


class FixedFitTest(unittest.TestCase):
    def test_task_capacity_policy_preserves_real_conflicts(self):
        from research.recovery_path_fit_gpu import capacity_decision
        low=[{'free_MiB':7000,'util_pct':17}]*3
        self.assertEqual(capacity_decision(low,False),'capacity_allows_coexistence')
        self.assertEqual(capacity_decision(low,True),'known_exclusive_owner')
        self.assertEqual(capacity_decision([{'free_MiB':100,'util_pct':1}]*3,False),'capacity_shortfall')
        self.assertEqual(capacity_decision([{'free_MiB':7000,'util_pct':90}]*3,False),'sustained_compute_pressure')
        self.assertEqual(capacity_decision([{'free_MiB':None,'util_pct':0}]*3,False),'telemetry_missing')
    def fixture(self):
        labels=np.zeros((8,6,2),dtype=np.float32);mask=np.ones_like(labels);mask[-1,3:]=0
        return {'z':np.zeros((8,266),dtype=np.float32),'labels':labels,'masks':mask,
                'target_physical':np.full_like(labels,.5),'teacher_steps':np.asarray(probe.STEPS)}, probe.bridge.ActionStats({'action':{'min':[0,0],'max':[1,1]}})

    def test_terminal_unexecuted_labels_do_not_change_metrics(self):
        a,s=self.fixture();p=np.zeros((8,6,2),dtype=np.float32)
        _,base=probe.metrics(a,p,s)
        p[-1,3:]=1000
        _,changed=probe.metrics(a,p,s)
        self.assertEqual(base,changed)
        self.assertEqual(changed[-1]['valid_lanes'],3)

    def test_committed_batch_is_not_forwarded_on_reentry(self):
        a,s=self.fixture();calls=[]
        cfg={'models':probe.MODELS,'digest':'fixture','max_attempted_batches':4}
        with tempfile.TemporaryDirectory(dir=probe.ROOT/'.runtime') as tmp:
            run=Path(tmp);probe.common.write_json(run/'PIPELINE_STATE.json',{'status':'RUNNING','stages':{}})
            def provider(c,a,m):
                calls.append(m)
                if m==probe.MODELS[1]: raise RuntimeError('fixture controlled interruption before output')
                return np.zeros((8,6,2),dtype=np.float32)
            with self.assertRaisesRegex(RuntimeError,'fixture'):
                probe.batch_loop(cfg,run,a,s,provider,Tick(),engineering=True)
            before=probe.common.sha256_file(run/(probe.MODELS[0]+'.npz'))
            # A crash after reservation cannot buy another implicit eight outputs.
            with self.assertRaisesRegex(ValueError,'uncommitted attempted'):
                probe.batch_loop(cfg,run,a,s,lambda *x:self.fail('must not re-forward'),Tick(),engineering=True)
            self.assertEqual(before,probe.common.sha256_file(run/(probe.MODELS[0]+'.npz')))
            self.assertEqual(calls,probe.MODELS[:2])

    def test_first_lane_physical_units(self):
        a,s=self.fixture();p=np.zeros((8,6,2),dtype=np.float32);p[0,0,0]=.002
        _,rows=probe.metrics(a,p,s)
        self.assertAlmostEqual(rows[0]['first_lane_l2_mm'],1,places=4)


if __name__=='__main__':unittest.main()
