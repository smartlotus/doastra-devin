"""Configuration comparisons must ignore clocks and quaternion sign,not geometry."""
import hashlib
from pathlib import Path
import tempfile
import unittest

import numpy as np

from research.ab_a_next import reset_configuration_cpu as audit


def values():
    result={k:np.zeros(shape,dtype='int64' if k=='wrapper_step' else 'float64') for k,shape in audit.SHAPES.items()}
    result['time']=np.array(76.026);result['qpos'][9]=1.
    return result


class ConfigurationTests(unittest.TestCase):
    def test_clock_and_warmstart_have_distinct_identity_roles(self):
        a=values();b={k:v.copy() for k,v in a.items()}
        b['time'][...]=77.;b['wrapper_step'][...]=1
        self.assertNotEqual(audit.field_hash(a,audit.FIELDS),audit.field_hash(b,audit.FIELDS))
        self.assertEqual(audit.field_hash(a,audit.NO_CLOCK),audit.field_hash(b,audit.NO_CLOCK))
        b['qacc_warmstart'][0]=1.
        self.assertNotEqual(audit.field_hash(a,audit.NO_CLOCK),audit.field_hash(b,audit.NO_CLOCK))
        self.assertTrue(audit.same_configuration(a,b))

    def test_digest_inequality_and_antipodal_quaternion_do_not_prove_novelty(self):
        a=values();b={k:v.copy() for k,v in a.items()}
        b['qpos'][9:13]*=-1.;b['qpos'][6]+=5e-7
        self.assertNotEqual(audit.field_hash(a,audit.CONFIG),audit.field_hash(b,audit.CONFIG))
        self.assertTrue(audit.same_configuration(a,b))
        b['qpos'][6]+=2e-6
        self.assertFalse(audit.same_configuration(a,b))

    def test_rotation_target_and_joint_thresholds_are_checked(self):
        a=values()
        for kind in ('rotation','target','joint'):
            b={k:v.copy() for k,v in a.items()}
            if kind=='rotation':b['qpos'][9:13]=[np.cos(1e-6),0.,0.,np.sin(1e-6)]
            elif kind=='target':b['target_body_position'][0]=2e-6
            else:b['qpos'][0]=2e-9
            with self.subTest(kind=kind):self.assertFalse(audit.same_configuration(a,b))

    def test_container_pin_and_legacy_numeric_dtype_are_enforced(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'fixture.npz';data=values()
            np.savez(path,**data);body=path.read_bytes()
            pin=dict(bytes=len(body),sha256=hashlib.sha256(body).hexdigest(),array_prefix='')
            self.assertEqual(audit.read_values(path,pin)['qpos'].shape,(13,))
            with self.assertRaises(ValueError):audit.read_values(path,dict(pin,sha256='0'*64))
            data['qpos']=data['qpos'].astype(np.float32);np.savez(path,**data);body=path.read_bytes()
            with self.assertRaises(ValueError):audit.read_values(path,dict(pin,bytes=len(body),sha256=hashlib.sha256(body).hexdigest()))


if __name__=='__main__':unittest.main()
