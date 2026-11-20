"""Pinned function comparison and synthetic vector sensitivity;no simulator."""
import copy
import importlib
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest

import numpy as np

TASK=Path(__file__).resolve().parents[2];sys.path.insert(0,str(TASK/'research/ab_a_next'))
m=importlib.import_module('reset_encoding_audit')


def environment(seed):
    rng=np.random.default_rng(seed)
    data=NS(qpos=rng.normal(size=7),qvel=rng.normal(size=6),act=np.zeros(0,dtype=np.float64),ctrl=rng.normal(size=5),
        mocap_pos=rng.normal(size=(1,3)),mocap_quat=rng.normal(size=(1,4)),qacc_warmstart=rng.normal(size=6),time=0.)
    return NS(data=data,model=NS(body_pos=rng.normal(size=(4,3))),sign_body=2,current_step=0)


class ResetEncodingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.report,cls.a,cls.b=m.run(TASK)
    def test_exact_frozen_encoders_canonical_ast_and_partition(self):
        self.assertEqual(self.report['status'],'FROZEN_A_B_RESET_ENCODING_AST_EQUIVALENT')
        u=self.report['native_encoding_union'];self.assertEqual([len(u[k]) for k in u],[24,21,45,276])
        self.assertFalse(self.report['inputs_pinned']);self.assertFalse(self.report['outcomes_used_for_selection'])
    def test_both_original_functions_match32_synthetic_vectors_with_noncontiguous_arrays(self):
        a=m.canonical_encoder(self.a);b=m.canonical_encoder(self.b)
        for seed in range(32):
            env=environment(seed)
            if seed%2:env.data.qpos=np.arange(14,dtype=np.float64)[::2]
            self.assertEqual(a(env),b(env))
    def test_each_native_field_target_and_clock_changes_the_digest(self):
        encoder=m.canonical_encoder(self.a);original=environment(7);digest=encoder(original)
        for key in ('qpos','qvel','act','ctrl','mocap_pos','mocap_quat','qacc_warmstart','time','target','wrapper_step'):
            env=copy.deepcopy(original)
            if key=='act':env.data.act=np.zeros(1,dtype=np.float64)
            elif key=='time':env.data.time=.002
            elif key=='target':env.model.body_pos[env.sign_body,0]+=.02
            elif key=='wrapper_step':env.current_step=1
            else:getattr(env.data,key).flat[0]+=.001
            with self.subTest(key=key):self.assertNotEqual(encoder(env),digest)
    def test_different_dtype_endianness_shape_and_changed_encoder_are_not_merged(self):
        encoder=m.canonical_encoder(self.a);original=environment(1);digest=encoder(original)
        for mutation in ('dtype','endian','shape'):
            env=copy.deepcopy(original)
            if mutation=='dtype':env.data.qpos=env.data.qpos.astype(np.float32)
            elif mutation=='endian':env.data.qpos=env.data.qpos.astype('>f8')
            else:env.data.qpos=env.data.qpos.reshape((1,7))
            self.assertNotEqual(encoder(env),digest)
        changed=self.b.replace(b'qacc_warmstart',b'qacc_warmstart_removed')
        with self.assertRaises(ValueError):m.compare(self.a,changed)


if __name__=='__main__':unittest.main()
