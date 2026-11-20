from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
from .offline import diagnose,inputs
from research.b1_formal30_20261024.cubeplace_unit import control_memory
from research.pusht_formal_act_20261024.portable_unit.manifest import digest,read

ROOT=Path(__file__).resolve().parents[2]
INPUT=ROOT/'.runtime/b1_min_train_adapter_20261021/input_v1'
CONTRACT=ROOT/'reports/branch1_fresh_resume_20261022/OFFLINE_TEACHER_PREFIX_CONTRACT.json'


class FixtureStudent:
    """No neural computation; exercises causal replay with actual teacher arrays."""
    def __init__(self):
        self.identity=dict(model_id='dose120_seed886101',model_sha256='fixture')
        self.stats={'fixture':'new model stats'};self.memory_module=control_memory
        self.memory=control_memory.ControlMemory('executed_target_v1');self.policy=Mock()
        self.calls=0;self.seen_memory=[]
    def reset(self,goal):
        self.memory.reset();self.policy.reset();self.goal=goal;self.generated_H16_chunks=0;self.pending=None
    def propose(self,observation):
        self.calls+=1;self.generated_H16_chunks+=1
        self.seen_memory.append(self.memory.executed_steps)
        self.pending=np.array([.2,-.1,.3,-.2])
        return dict(raw_action=self.pending.copy(),memory_before=self.memory.channel())
    def accepted(self,*args):raise AssertionError('Student output must never enter teacher memory')


class OfflineTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory(dir=ROOT/'.runtime');self.addCleanup(tmp.cleanup)
        self.output=Path(tmp.name)/'offline';self.student=FixtureStudent();self.boundary=Mock()
    def run_diagnostic(self):
        return diagnose(INPUT,CONTRACT,self.output,self.student,model_sha256='fixture',
                        stats_sha256=digest(self.student.stats),boundary=self.boundary)

    def test_real_teacher_arrays_causal_memory_and_metric_denominators(self):
        result=self.run_diagnostic();contract,_=inputs(INPUT,CONTRACT)
        teacher=np.asarray([r['teacher_action'] for r in contract['rows']])
        np.testing.assert_allclose(result['raw_action_mae'],np.abs(teacher-[.2,-.1,.3,-.2]).mean(axis=0))
        self.assertEqual(self.student.calls,16);self.assertEqual(self.student.seen_memory,list(range(16)))
        self.assertEqual(result['generated_H16_chunks'],16)
        self.assertEqual(result['nonzero_teacher_sign_agreement']['dx']['nonzero_teacher_count'],4)
        self.assertEqual(result['nonzero_teacher_sign_agreement']['dy']['nonzero_teacher_count'],6)
        self.assertEqual(result['nonzero_teacher_sign_agreement']['gripper'],dict(nonzero_teacher_count=16,matching_sign_count=16))
        self.assertIsNone(self.student.goal);self.assertEqual(self.student.memory.executed_steps,0)
        self.assertFalse(result['release_eligible'])
        with self.assertRaises(FileExistsError):self.run_diagnostic()
        self.assertEqual(self.student.calls,16)

    def test_stop_keeps_incomplete_evidence_without_replay(self):
        self.boundary.ensure.side_effect=[None,None,RuntimeError('STOP')]
        with self.assertRaisesRegex(RuntimeError,'STOP'):self.run_diagnostic()
        self.assertEqual(self.student.calls,2);self.assertFalse((self.output/'RESULT.json').exists())
        self.assertTrue((self.output/'OPENED.json').exists());self.assertIsNone(self.student.goal)

    def test_engineering_stats_substitution_refused_before_forward(self):
        with self.assertRaisesRegex(ValueError,'stats'):
            diagnose(INPUT,CONTRACT,self.output,self.student,model_sha256='fixture',stats_sha256='0'*64,boundary=self.boundary)
        self.assertEqual(self.student.calls,0);self.assertFalse(self.output.exists())

    def test_environment_durable_before_first_query_and_bound_to_result(self):
        from research.b1_cloud_eval_20261021.adapter import sha
        original=self.student.propose
        def propose(observation):
            self.assertEqual(read(self.output/'EXECUTION_ENVIRONMENT.json'),{'fixture':True})
            return original(observation)
        self.student.propose=propose
        result=diagnose(INPUT,CONTRACT,self.output,self.student,model_sha256='fixture',
            stats_sha256=digest(self.student.stats),boundary=self.boundary,
            execution_environment={'fixture':True})
        self.assertEqual(result['execution_environment_sha256'],sha(self.output/'EXECUTION_ENVIRONMENT.json'))
