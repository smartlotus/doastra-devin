"""Source-only plugin and scheduling counterexamples; never qualifies OSMesa."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
from extensions.can_r2 import c3_local_supervisor as supervisor
from extensions.can_r2.c3_local_cli import budget_decision,PRECISION_SOURCE

ROOT=Path(__file__).resolve().parents[2]


class SourcePolicyTests(unittest.TestCase):
    def test_real_pinned_registry_selects_local_class_before_platform_load(self):
        code="""import sys
from extensions.can_r2 import c3_local_loader as loader
loader.record=lambda *a,**k:None
import OpenGL
from OpenGL.plugins import PlatformPlugin
before={p.name:p.import_path for p in PlatformPlugin.all()}
loader.select_platform()
after={p.name:p.import_path for p in PlatformPlugin.all()}
assert 'OpenGL.platform' not in sys.modules
assert after.pop('osmesa')==loader.PLUGIN_PATH
before.pop('osmesa');assert before==after
sys.modules['OpenGL.platform']=None
try:loader.select_platform()
except ValueError:pass
else:raise AssertionError('Late selection must refuse, never pretend local binding')
print('PINNED_REAL_REGISTRY_ONLY_NO_NATIVE_BINDING_LOADED')
"""
        env=dict(os.environ,PYTHONPATH=str(ROOT/'.runtime/c3_opengl_registry_source')+os.pathsep+str(ROOT),PYTHONDONTWRITEBYTECODE='1')
        p=subprocess.run([sys.executable,'-B','-c',code],cwd=ROOT,env=env,capture_output=True,text=True,timeout=10)
        self.assertEqual(p.returncode,0,p.stderr);self.assertIn('NO_NATIVE_BINDING_LOADED',p.stdout)

    def test_new_phase_baseline_still_obeys_old_historical_limit(self):
        g=dict(original_account_baseline=195.77,shared_account_cap=2,package_account_baseline=194.89,package_shared_account_cap=.15)
        sample=lambda b:dict(precision_source=PRECISION_SOURCE,balance=b)
        self.assertEqual(budget_decision(g,sample(194.89))['decision'],'ADMIT')
        self.assertEqual(budget_decision(g,sample(194.74))['reason'],'C3_CUMULATIVE_SHARED_CAP_REACHED')
        self.assertEqual(budget_decision(g,sample(193.77))['reason'],'HISTORICAL_SHARED_CAP_REACHED')
        with self.assertRaises(ValueError):budget_decision(g,dict(balance=194.89,display='194.89'))


@unittest.skipUnless(sys.platform=='linux','Uses actual Linux process identity for fixtures')
class ConditionalTests(unittest.TestCase):
    def fixture(self,math_pass,sync_failure=False):
        with tempfile.TemporaryDirectory(dir=ROOT/'.runtime') as name:
            base=Path(name);(base/'SOURCE_PACKAGE.tar.gz').write_bytes(b'fixture')
            c=dict(job='CAN_C3_RTLD_LOCAL_V1',source_files={},engineering_seed=42,restore_deadline_epoch=time.time()+100,stop_new_native_epoch=time.time()+200,sync_deadline_epoch=time.time()+300,output_bytes=1024**2,child_rss_soft_stop_bytes=3*1024**3,cells=[dict(label='LOCAL_MATH'),dict(label='LOCAL_MAKE')]);raw=json.dumps(c).encode();(base/'NATIVE_CONTRACT.json').write_bytes(raw);calls=[]
            class Drive:
                def __init__(self,*a):pass
                def bind(self,*a):return {'line':'can'}
                def put(self,p,g,deadline):
                    if sync_failure and g.endswith('condition_LOCAL_MATH'):raise RuntimeError('fixture sync error')
                    p=Path(p);return dict(provider_readback=True,bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
            class Child:
                def __init__(self,args,**kw):
                    self.pid=os.getpid();self.returncode=0
                    if 'c3_local_restore.py' in ' '.join(args):(base/'ENVIRONMENT_RESTORED.json').write_text('{}')
                    elif 'c3_local_worker.py' in ' '.join(args):
                        label=args[-1];calls.append(label);out=base/'conditions'/label;out.mkdir(parents=True)
                        if label=='LOCAL_MATH' and not math_pass:self.returncode=-11
                        else:(out/'RESULT.json').write_text(json.dumps(dict(status='C3_LOCAL_MATH_PASS' if label=='LOCAL_MATH' else 'C3_LOCAL_MAKE_CLOSE_PASS')))
                    else:raise AssertionError('Unexpected fixture subprocess')
                def poll(self):return self.returncode
            with patch.dict(os.environ,{'CAN_NATIVE_CONTRACT_SHA256':hashlib.sha256(raw).hexdigest()}),patch.object(supervisor,'PublicDrive',Drive),patch.object(supervisor.subprocess,'Popen',Child):supervisor.main(base)
            v=json.loads((base/'SUPERVISOR_RESULT.json').read_text())['outcome']
            self.assertEqual(calls,['LOCAL_MATH','LOCAL_MAKE'] if math_pass and not sync_failure else ['LOCAL_MATH'])
            if sync_failure:self.assertEqual(v['conditions'][0]['synchronization'],'LOCAL_COMPLETE_UNSYNCED')
            else:self.assertEqual(v['not_run'],[] if math_pass else ['LOCAL_MAKE'])
            self.assertTrue(json.loads((base/'OWNER_EXIT.json').read_text())['no_more_native'])

    def test_math_crash_never_constructs_can(self):self.fixture(False)
    def test_only_math_exit_pass_and_provider_commit_allow_make(self):self.fixture(True)
    def test_unsynced_math_never_starts_make(self):self.fixture(True,True)


if __name__=='__main__':unittest.main()
