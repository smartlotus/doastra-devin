"""Original producer witness matches A's logical serializer,not geometry proof."""
import ast
import hashlib
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

import numpy as np

TASK=Path(__file__).resolve().parents[2]


def function(path,name,pin):
    body=path.read_bytes()
    if hashlib.sha256(body).hexdigest()!=pin:raise ValueError('Exact original serializer source differs')
    fn,=[n for n in ast.parse(body).body if isinstance(n,ast.FunctionDef) and n.name==name]
    scope=dict(np=np,hashlib=hashlib)
    exec(compile(ast.Module(body=[fn],type_ignores=[]),'pinned_pure_serializer','exec'),scope)
    return scope[name]


class LegacyEncodingTests(unittest.TestCase):
    def test_frozen_legacy_and_A_sources_agree_on32_typed_vectors(self):
        old=function(TASK/'reports/ab_a_next/input_preparation/reset_generator_009/sources/research/fte_followup/recovery_validation.py',
            'physical_initial_state','c2ea674cef447901229771095aa615ecac712875b23554c3729220fe3c12ac55')
        new=function(TASK/'reports/ab_a_next/input_preparation/reset_encoding_004/PINNED_A_MODULE_SOURCE.txt',
            'physical_reset_sha','5333858f0577e4e8cd815eab5791d239d74013359c5ebec7bd989c3eeb7e1874')
        for seed in range(32):
            rng=np.random.default_rng(seed)
            data=NS(qpos=rng.normal(size=13),qvel=rng.normal(size=12),act=np.zeros(0),ctrl=rng.normal(size=6),
                mocap_pos=rng.normal(size=(1,3)),mocap_quat=rng.normal(size=(1,4)),qacc_warmstart=rng.normal(size=12),time=76.026)
            if seed%2:data.qpos=np.arange(26,dtype=np.float64)[::2]
            if seed%3==0:data.qvel=data.qvel.astype('>f8')
            env=NS(data=data,model=NS(body_pos=rng.normal(size=(2,3))),sign_body=1,current_step=seed)
            digest,payload=old(NS(env=env))
            with self.subTest(seed=seed):
                self.assertEqual(digest,new(env));self.assertEqual(len(payload),10)
                self.assertEqual(payload['time'].dtype,np.dtype('float64'));self.assertEqual(payload['wrapper_step'].dtype,np.dtype('int64'))


if __name__=='__main__':unittest.main()
