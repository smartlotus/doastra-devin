"""Bounded scheduling and factor identity fixtures; no JIT/robotics/VM."""
import ast
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from extensions.can_r2 import jit_factorial_supervisor as supervisor
from extensions.can_r2.jit_factorial_worker import extract_math,factor_valid,NoRoboticsImports
from extensions.can_r2.jit_factorial_cli import cost_check

ROOT=Path(__file__).resolve().parents[2]
LABELS=['O0_AS8','O1_AS8','O0_FREE','O1_FREE']


class SourceTests(unittest.TestCase):
    def test_exact_function_depends_only_on_numpy(self):
        p=ROOT/'reports/branch3_can_r2_20261020/jit_factorial_v1/fixed_source/robosuite/utils/transform_utils.py'
        node=extract_math(p.read_text(),None)
        self.assertEqual(node.name,'mat2quat');self.assertEqual(node.decorator_list,[])
        compile(ast.Module(body=[node],type_ignores=[]),str(p),'exec')
        with self.assertRaises(ValueError):extract_math('@jit_decorator\ndef mat2quat(x):\n return mystery(x)',None)

    def test_no_import_is_not_assumed_to_mean_no_loaded_osmesa(self):
        self.assertTrue(factor_valid([],False,'/tmp/libOSMesa.so'))
        self.assertFalse(factor_valid(['/tmp/libOSMesa.so'],False,'/tmp/libOSMesa.so'))
        self.assertTrue(factor_valid(['/tmp/libOSMesa.so'],True,'/tmp/libOSMesa.so'))
        self.assertFalse(factor_valid(['/different/libOSMesa.so'],True,'/tmp/libOSMesa.so'))

    def test_robotics_imports_are_explicitly_denied(self):
        finder=NoRoboticsImports()
        for name in ['mujoco','robosuite.utils.transform_utils','OpenGL.osmesa']:
            with self.assertRaises(ImportError):finder.find_spec(name)
        self.assertIsNone(finder.find_spec('numpy'))

    def test_both_package_and_original_cost_limits_apply(self):
        grant=dict(original_account_baseline=195.77,shared_account_cap=2,package_account_baseline=194.93,package_shared_account_cap=.15)
        self.assertEqual(cost_check(grant,194.90)['package']['own_endpoint_fee'],'UNKNOWN')
        with self.assertRaises(ValueError):cost_check(grant,194.77)
        with self.assertRaises(ValueError):cost_check(grant,194.94)


@unittest.skipUnless(sys.platform=='linux','Linux process identity fixtures')
class LifecycleTests(unittest.TestCase):
    def fixture(self,sync_error=False):
        with tempfile.TemporaryDirectory(dir=ROOT/'.runtime') as folder:
            base=Path(folder);(base/'SOURCE_PACKAGE.tar.gz').write_bytes(b'fixture')
            c=dict(job='CAN_C2_JIT_FACTORIAL_V1',source_files={},engineering_seed=42,restore_deadline_epoch=time.time()+100,stop_new_native_epoch=time.time()+200,sync_deadline_epoch=time.time()+300,output_bytes=1024**2,child_rss_soft_stop_bytes=3*1024**3,cells=[dict(label=x) for x in LABELS])
            raw=json.dumps(c).encode();(base/'NATIVE_CONTRACT.json').write_bytes(raw);calls=[]
            class Drive:
                def __init__(self,*args):pass
                def bind(self,*args):return {'line':'can'}
                def put(self,path,generation,deadline):
                    if sync_error and generation.endswith('condition_O0_AS8'):raise RuntimeError('Fixture sync failure')
                    p=Path(path);return dict(provider_readback=True,bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),file_id=generation)
            class Child:
                def __init__(self,args,**kw):
                    self.pid=os.getpid();self.returncode=0
                    if 'jit_factorial_restore.py' in ' '.join(args):(base/'ENVIRONMENT_RESTORED.json').write_text('{}')
                    elif 'jit_factorial_worker.py' in ' '.join(args):
                        mode=args[-1];calls.append(mode);out=base/'conditions'/mode;out.mkdir(parents=True)
                        if mode=='O0_AS8':self.returncode=-11
                        else:(out/'RESULT.json').write_text('{"status":"PURE_MATH_CELL_PASS"}')
                    else:raise AssertionError('Unexpected process')
                def poll(self):return self.returncode
            with patch.dict(os.environ,{'CAN_NATIVE_CONTRACT_SHA256':hashlib.sha256(raw).hexdigest()}),patch.object(supervisor,'PublicDrive',Drive),patch.object(supervisor.subprocess,'Popen',Child):supervisor.main(base)
            result=json.loads((base/'SUPERVISOR_RESULT.json').read_text())['outcome']
            if sync_error:
                self.assertEqual(calls,LABELS[:1]);self.assertEqual(result['conditions'][0]['synchronization'],'LOCAL_COMPLETE_UNSYNCED')
            else:
                self.assertEqual(calls,LABELS);self.assertEqual(result['status'],'FACTORIAL_FOUR_CELLS_COMPLETE');self.assertEqual(result['conditions'][0]['exit']['exit_code'],-11)
            self.assertTrue(json.loads((base/'OWNER_EXIT.json').read_text())['no_more_native'])
            self.assertTrue((base/'final_DRIVE_RECEIPT.json').exists())

    def test_closed_first_crash_does_not_erase_other_three_contrasts(self):self.fixture()
    def test_sync_failure_preserves_attempt_and_prevents_more_unsaved_cells(self):self.fixture(True)


if __name__=='__main__':unittest.main()
