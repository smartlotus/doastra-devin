import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile
import time
import threading
import subprocess
import sys
from unittest import mock
from types import SimpleNamespace
import unittest
from . import worker, packet

ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/'reports/project_status_20261028/act_runtime024'


def partial(config,event,stop,phase):
    yield dict(model='24_7101',root=1,quarter=0,t=0)
    raise ValueError('synthetic transport failure')


def hanging(config,event,stop,phase):
    yield dict(model='24_7101',root=1,quarter=0,t=0)
    time.sleep(30)


def expired_inference(config,event,stop,phase):
    phase.value=time.monotonic()-901
    yield dict(model='24_7101',root=1,quarter=0,t=0)
    time.sleep(30)


def complete(config,event,stop,phase):
    from research.act_continuation_20261027.resume_science_20261028 import audit
    phase.value=time.monotonic()
    for m in audit.MODELS:
        for q in audit.read(audit.OUT/'PLAN.json')['queries']:
            yield dict(model=m,root=q['root'],quarter=q['quarter'],t=q['t'])


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=BASE);self.base=Path(self.temp.name)
        self.config=dict(output=str(self.base/'run'),source_root=str(ROOT),stop_path=str(self.base/'STOP'),setup_seconds=3,total_seconds=6,api_factory='unused:unused')
    def tearDown(self): self.temp.cleanup()
    def run_fixture(self,name): return worker.run(self.config,implementation=__name__+':'+name)
    def test_partial_error_retained(self):
        result=self.run_fixture('partial');self.assertEqual(result['persisted_rows'],1)
        self.assertEqual(result['status'],'PARTIAL_OR_ERROR');self.assertTrue((self.base/'run/ERRORS.jsonl').is_file())
    def test_hung_call_deadline(self):
        result=self.run_fixture('hanging');self.assertEqual(result['reason'],'SETUP_DEADLINE')
        self.assertFalse(result['child_alive']);self.assertEqual(result['persisted_rows'],1)
    def test_stop_before_no_child(self):
        Path(self.config['stop_path']).touch();result=self.run_fixture('partial')
        self.assertEqual(result['reason'],'STOP_BEFORE_START');self.assertEqual(result['persisted_rows'],0)
    def test_live_stop(self):
        timer=threading.Timer(1,lambda:Path(self.config['stop_path']).touch());timer.start()
        try:result=self.run_fixture('hanging')
        finally:timer.join()
        self.assertEqual(result['reason'],'STOP_REQUESTED');self.assertFalse(result['child_alive'])
    def test_inference_deadline(self):
        result=self.run_fixture('expired_inference');self.assertEqual(result['reason'],'INFERENCE_DEADLINE')
        self.assertFalse(result['child_alive'])
    def test_fixed_order_and_no_replay(self):
        result=self.run_fixture('complete');self.assertEqual(result['status'],'COMPLETE_FIXED_384')
        with self.assertRaises(FileExistsError):self.run_fixture('complete')
    def test_selected_archive_hash_and_escape(self):
        tar=self.base/'tiny.tar';body=b'fixture'
        with tarfile.open(tar,'w') as f:
            info=tarfile.TarInfo('arrays/a.npy');info.size=len(body);f.addfile(info,io.BytesIO(body))
        rows=[dict(relative_path='arrays/a.npy',size_bytes=len(body),sha256=hashlib.sha256(body).hexdigest())]
        boundary=worker.Boundary(lambda:False,time.monotonic()+5)
        worker.extract_arrays(tar,rows,self.base/'ok',boundary)
        self.assertEqual((self.base/'ok/arrays/a.npy').read_bytes(),body)
        rows[0]['sha256']='0'*64
        with self.assertRaises(ValueError):worker.extract_arrays(tar,rows,self.base/'bad',boundary)
        self.assertFalse((self.base/'bad/arrays/a.npy').exists())
    def test_source_packet_only(self):
        rows=packet.build(ROOT,self.base/'packet')
        self.assertLess(sum(r['bytes'] for r in rows),10*1024**2)
        names={r['path'] for r in rows}
        self.assertIn('research/pusht_dataset192_export_fix_20261023/sharded.py',names)
        self.assertIn('research/pusht_formal_act_20261024/portable_unit/vendor_data.py',names)
    def test_isolated_packet_production_boundary(self):
        target=self.base/'isolated';rows=packet.build(ROOT,target)
        self.assertIn('research/__init__.py',{r['path'] for r in rows})
        script='''
import json,sys,time
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path.cwd()))
from research.act_continuation_20261027.runtime024.worker import production
from research.act_time_20261021.formal_data_transport import implementation
assert implementation().SCHEMA == 'doastra.ordered-tar-shards.v1'
def factory(): raise AssertionError('Provider must not be reached')
config=dict(source_root=str(Path.cwd()),output=str(Path.cwd()/'trial'),api_factory='__main__:factory',_started=time.monotonic(),setup_seconds=10)
Path(config['output']).mkdir()
try: next(production(config,lambda *args:None,lambda:True,SimpleNamespace(value=0)))
except RuntimeError as e: assert str(e)=='STOP_REQUESTED',str(e)
else: raise AssertionError('Expected early production STOP')
for name,module in list(sys.modules.items()):
    if name=='research' or name.startswith('research.'):
        path=getattr(module,'__file__',None)
        if path: Path(path).resolve().relative_to(Path.cwd())
print('ISOLATED_PACKET_IMPORT_AND_PRODUCTION_STOP_PASS')
'''
        result=subprocess.run([sys.executable,'-I','-B','-c',script],cwd=target,capture_output=True,text=True,timeout=20)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)
        self.assertIn('PRODUCTION_STOP_PASS',result.stdout)
    def test_dataset_accesses_only_selected96(self):
        import numpy as np
        from research.pusht_formal_act_20261024.portable_unit.dataset_adapter import Dataset
        manifest=json.loads((ROOT/'research/pusht_formal_act_20261024/data_manifest.json').read_bytes())
        selected=manifest['data']['small_episode_ids']; by={r['id']:r for r in manifest['episodes']}
        expected={path for name in selected for path in by[name]['arrays'].values()};seen=[]
        lookup={path:(row,key) for row in manifest['episodes'] for key,path in row['arrays'].items()}
        def fake_load(path,**kwargs):
            relative=Path(path).relative_to(self.base).as_posix();seen.append(relative);row,key=lookup[relative];n=row['steps']
            shape=(n+1,224,224,3) if key.startswith('cam_') else (n+1,5) if key=='joint_state' else (n,2)
            return np.broadcast_to(np.zeros((),dtype=np.uint8 if key.startswith('cam_') else np.float32),shape)
        with mock.patch('numpy.load',side_effect=fake_load):dataset=Dataset(self.base,manifest,selected)
        self.assertEqual(len(dataset.rows),24);self.assertEqual(len(seen),96);self.assertEqual(set(seen),expected)
        mapping=json.loads((ROOT/'reports/project_status_20261028/act_resume_science019/ASSET_MAP001.json').read_bytes())
        self.assertEqual(expected,{r['relative_path'] for r in mapping['dataset']['arrays']})
    def test_stubborn_child_exit_not_claimed(self):
        proc=mock.Mock();proc.is_alive.return_value=True
        stopped=mock.Mock()
        self.assertFalse(worker.stop_owned_child(proc,stopped))
        self.assertEqual(proc.join.call_args_list,[mock.call(.25),mock.call(5),mock.call(5)])
        proc.terminate.assert_called_once();proc.kill.assert_called_once()
    def test_unconfirmed_exit_has_no_terminal(self):
        proc=mock.Mock(pid=123,exitcode=None);proc.is_alive.return_value=True
        ctx=mock.Mock();ctx.Process.return_value=proc;ctx.Value.return_value=SimpleNamespace(value=0)
        self.config['total_seconds']=.000001
        with mock.patch.object(worker.mp,'get_context',return_value=ctx):result=worker.run(self.config)
        self.assertEqual(result['status'],'CHILD_EXIT_UNCONFIRMED')
        self.assertTrue((self.base/'run/EXIT_UNCONFIRMED.json').is_file())
        self.assertFalse((self.base/'run/TERMINAL.json').exists())


if __name__=='__main__':unittest.main()
