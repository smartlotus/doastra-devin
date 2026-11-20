"""Full diagnostic orchestration with fake Python native objects only."""
from pathlib import Path
import json
import sys
import time
import tempfile
import types
import unittest
from unittest.mock import patch
import numpy as np
from scripts.colab_cli_20261020.saved_timing_native import (
    EXPECTED,API_LIMITS,digest,run,sha,verify_platform_environment,
)
from tests import test_saved_timing_native as boundary_tests


class FlowTests(unittest.TestCase):
    def authorization(self,c):
        return boundary_tests.TimingTests.authorization(self,c)

    def test_both_osmesa_variables_required_before_native_import(self):
        with patch('sys.platform','linux'):
            for values in ({}, {'MUJOCO_GL':'osmesa'}, {'PYOPENGL_PLATFORM':'osmesa'},
                           {'MUJOCO_GL':'osmesa','PYOPENGL_PLATFORM':'egl'}):
                with self.subTest(values=values),patch.dict('os.environ',values,clear=True),\
                     self.assertRaises(ValueError):verify_platform_environment()
            with patch.dict('os.environ',{'MUJOCO_GL':'osmesa','PYOPENGL_PLATFORM':'osmesa'},clear=True):
                verify_platform_environment()

    def test_full_orchestration_with_fake_native_counts_and_immutable_live(self):
        # Exercise the actual49-control worker control-flow with fake Python
        # objects only. This is deliberately not a MuJoCo/native qualification.
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);package=root/'package';package.mkdir();(package/'metadata').mkdir()
            library=package/'libmujoco.so.3.3.7';library.write_bytes(b'fake-library-not-native')
            env=dict(python=sys.version,versions={},mujoco_library_sha256=sha(library))
            (package/'metadata/OLD_NATIVE_ENVIRONMENT.json').write_text(json.dumps(env))
            image=np.zeros((2,2,3),np.uint8)
            initial=dict(packet=dict(seed=2036102999,delta=[0,0],integration=np.array([0]),
                                    model_body_pos=np.zeros((1,3))),state={'index':0},
                         pixels={c:image.copy() for c in ('cam_top','cam_side')})
            trace=dict(actions=[np.zeros(2,np.float32) for _ in range(49)],
                       states=[{'index':i} for i in range(50)])
            frames={i:dict(state={'index':i},pixels=initial['pixels']) for i in (0,1,49)}
            class Data:
                def __init__(self):self.steps=0
                def __getstate__(self):return self.steps
            fake=types.ModuleType('mujoco');fake.__file__=str(package/'__init__.py')
            for name in API_LIMITS:setattr(fake,name,lambda *a,**k:None)
            fake.mj_step=lambda model,data:setattr(data,'steps',data.steps+1)
            class Renderer:
                def update_scene(self,data,**kw):pass
                def render(self):return image.copy()
            class World:
                def __init__(self,c,ledger):
                    self.ledger=ledger;ledger.charge('model_constructors');ledger.charge('data_constructors',2)
                    self.live=Data();self.trial=Data();self.model=types.SimpleNamespace(body_pos=np.zeros((1,3)))
                    self.renderer=None
                def reset(self,seed,delta,kind):
                    self.ledger.charge(kind);fake.mj_resetDataKeyframe(self.model,self.live,0)
                    self.ledger.charge('forward_calls');fake.mj_forward(self.model,self.live)
                    return self.record(self.live)
                def integration(self,data):return np.array([data.steps])
                def record(self,data):return {'index':data.steps//50}
                def step(self,data,action,kind):
                    self.ledger.reserve(live_controls=1,live_physics=50)
                    for _ in range(50):
                        fake.mj_step(self.model,data);self.ledger.confirm_call('live_physics')
                    self.ledger.confirm_call('live_controls');return self.record(data)
                def images(self):
                    if self.renderer is None:
                        self.ledger.charge('renderer_constructors');self.renderer=Renderer()
                    self.ledger.charge('renders',2);return {c:image.copy() for c in ('cam_top','cam_side')}
                def copy_live_to_trial(self,kind):
                    self.ledger.charge(kind);self.trial.steps=self.live.steps
                def close(self):pass
            rules=types.ModuleType('pusht_r2.rules')
            rules.replay_errors=lambda expected,actual:{'index':dict(passed=expected==actual,max_error=0)}
            worldmodule=types.ModuleType('pusht_r2.world');worldmodule.World=World
            parent=types.ModuleType('pusht_r2');parent.__path__=[]
            c=dict(package_inputs={},diagnostic_source_sha256=sha(Path(run.__code__.co_filename)),
                fixture_sha256='fixture',world_config={},failed_comparison_reference={'comparisons':[]})
            c['contract_id']=digest(c);a=self.authorization(c);a['hard_deadline']=time.time()+900
            before=list(sys.path)
            try:
                with patch.dict(sys.modules,{'mujoco':fake,'pusht_r2':parent,
                    'pusht_r2.world':worldmodule,'pusht_r2.rules':rules}),patch('sys.platform','linux'),\
                    patch.dict('os.environ',{'MUJOCO_GL':'osmesa','PYOPENGL_PLATFORM':'osmesa'}),\
                    patch('scripts.colab_cli_20261020.saved_timing_native.load_fixture',return_value=(initial,trace,frames)),\
                    patch('signal.signal',return_value=None),patch('signal.setitimer',create=True),patch('signal.SIGALRM',14,create=True),patch('signal.ITIMER_REAL',0,create=True):
                    status=run(package,root/'output',c,a)
            finally:sys.path[:]=before
            self.assertEqual(status,'FROZEN_TIMING_REPRODUCTION_PASS_NOT_COLLECTION_ADMISSION')
            saved=json.loads((root/'output/RESULT.json').read_text())
            self.assertEqual(saved['native_charged'],EXPECTED)
            self.assertEqual(saved['public_api_calls'],API_LIMITS)
            self.assertEqual(saved['formal_updates'],0)
            self.assertEqual(len(saved['comparisons']),3)


if __name__=='__main__':unittest.main()
