"""Fresh selector uses original priority and refuses incomplete or malformed actual byte views."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import fresh

BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]


class SelectionCases(unittest.TestCase):
    def test_real35_is_not_promoted_to120_or_first30(self):
        state=fresh.read(ROOT/'reports/branch1_fresh120_continuation_v3_20261021/CAMPAIGN_STATE.json')
        registry=fresh.read(ROOT/'reports/branch1_b1_1_api_20261021/packet_v2/science/FRESH120_ROOT_REGISTRY.json')
        result=fresh.selection(state,registry)
        self.assertEqual((result['qualified'],result['missing']),(35,85))
        self.assertEqual(result['base30_roots'],[])
        with self.assertRaises(ValueError):fresh.selection(state,registry,require120=True)

    def test_preregistered_priority_not_completion_order(self):
        registry=fresh.read(ROOT/'reports/branch1_b1_1_api_20261021/packet_v2/science/FRESH120_ROOT_REGISTRY.json')
        state={'rows':[dict(root=r,status='COMPLETED_SUCCESS' if i<120 else 'NOT_RUN') for i,r in enumerate(registry['registered_roots'])]}
        result=fresh.selection(state,registry,require120=True)
        expected=[r for r in registry['base30_priority'] if r in set(registry['registered_roots'][:120])][:30]
        self.assertEqual(result['base30_roots'],expected)
        self.assertNotEqual(expected,registry['registered_roots'][:30])


class SourceBytesCases(unittest.TestCase):
    def test_real_npz_view_good_and_wrong_action_dimension_refused(self):
        with tempfile.TemporaryDirectory(dir=BASE,prefix='fixture_view_') as tmp:
            p=Path(tmp);root=944035;n=3
            expected={'task_spec':{'task':'cube_place','image_size':128,'max_delta':.008},'source_identity':{'files':{'env':'fixture_sha'}},'packages':{'mujoco':'fixture_only'}}
            identity={'source_identity':expected['source_identity']}
            identity_hash=hashlib.sha256((json.dumps(identity,sort_keys=True,allow_nan=False)+'\n').encode()).hexdigest()
            def write(name,value):(p/name).write_text(json.dumps(value),encoding='utf8')
            write('contract.json',dict(schema='doastra.b1.cloud.continuation_unit.v1',source_branch='FRESH_SAME_CLOUD120_MAX133',root=root,task_spec=expected['task_spec'],source_identity=expected['source_identity']))
            write('manifest.json',dict(identity=identity,identity_hash=identity_hash))
            write('environment.json',dict(boot_id='FIXTURE',backend='osmesa',task_spec=expected['task_spec'],packages=expected['packages']))
            write('exit.json',dict(status='EXACT_CHILD_EXIT_OBSERVED',exit_code=0,interrupted=False,contract_sha256=fresh.sha(p/'contract.json'),boot_id='FIXTURE'))
            def fixture(action_dim):
                np.savez(p/'trace.npz',action=np.zeros((n,action_dim)),**{'observation.state':np.zeros((n+1,6)),
                    'observation.images.cam_top':np.zeros((n+1,128,128,3),np.uint8),
                    'observation.images.cam_side':np.zeros((n+1,128,128,3),np.uint8),
                    'goal_pose':np.tile([.2,.1,.01,1.,0,0,0],(n+1,1)),'object_pose':np.tile([.1,0,.01,1.,0,0,0],(n+1,1)),
                    'time':np.arange(n+1)/10})
                raw=fresh.sha(p/'trace.npz')
                write('receipt.json',dict(seed=root,index=root,source='simulation_expert',success=True,termination='success',error=None,steps=n,trace_sha256=raw,identity=identity_hash))
                receipt=fresh.sha(p/'receipt.json');contract=fresh.sha(p/'contract.json')
                write('commit.json',dict(root=root,trace_sha256=raw,episode_sha256=receipt,contract_sha256=contract))
                write('audit.json',dict(status='PASS_INDEPENDENT_CLOUD_SOURCE_ADMISSION',source_writer_exited=True,source_contract_sha256=contract,units=[dict(root=root,status='PASS',success=True,trace_sha256=raw,episode_sha256=receipt)],confirmed=dict(accepted_controls=n,teacher_queries=n,step_attempts=n,resets=1,mj_step=250+50*n,RGB_render_calls=2*(n+1),neural_policy_allocations=0,optimizer_updates=0)))
                mapping={'raw':'trace.npz','receipt':'receipt.json','commit':'commit.json','contract':'contract.json','manifest':'manifest.json','source_admission':'audit.json','worker_exit':'exit.json','environment':'environment.json'}
                return dict(root=root,provider_locator='LOCAL_FIXTURE_ONLY_NOT_TRAINING',files={key:dict(path=name,bytes=(p/name).stat().st_size,sha256=fresh.sha(p/name)) for key,name in mapping.items()})
            ref=fixture(4);row,arrays,source,paths=fresh.source_unit(p,ref,expected)
            self.assertEqual(arrays['action'].shape,(3,4));self.assertEqual(row['frames'],3)
            self.assertNotIn('object_pose',arrays);self.assertNotIn('phase',arrays)
            with self.assertRaises(ValueError):fresh.source_unit(p,fixture(3),expected)


if __name__=='__main__':unittest.main()
