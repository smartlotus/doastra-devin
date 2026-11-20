"""Sleep-only actual Windows chains plus isolated noncredential notebook rebinding."""
import json,subprocess,tempfile,time,unittest
from pathlib import Path
from . import launch as m,rebind005

class HostParentTests(unittest.TestCase):
    def test_actual_native_parent_and_venv_redirector(self):
        code="import os,sys,json,subprocess;child='import os,json,time;print(json.dumps(dict(pid=os.getpid(),ppid=os.getppid())),flush=True);time.sleep(.1)';p=subprocess.Popen([sys.executable,'-B','-c',child],stdout=subprocess.PIPE,text=True);v=json.loads(p.stdout.readline());p.wait(timeout=5);print(json.dumps(dict(parent=os.getpid(),popen=p.pid,child=v)))"
        values=[]
        for python in (m.ROOT/'.runtime/kaggle_adapter_20261024/venv/Scripts/python.exe',Path('C:/Users/28389/anaconda3/python.exe')):
            p=subprocess.run([str(python),'-B','-c',code],capture_output=True,text=True,check=True,timeout=10);values.append(json.loads(p.stdout))
        venv,native=values
        self.assertNotEqual(venv['parent'],venv['child']['ppid']);self.assertEqual(venv['popen'],venv['child']['ppid'])
        self.assertEqual(native['popen'],native['child']['pid']);self.assertEqual(native['parent'],native['child']['ppid'])
        print('ACTUAL_SLEEP_ONLY_CHAINS='+json.dumps(values))
    def test_rebind_preserves_provider_inputs_and_metadata(self):
        root=m.ROOT/'reports/act_eval_suffix_kaggle_20261026/prospective_mainline002_launch'
        fixtures=root/'host005_fixtures';fixtures.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=fixtures) as tmp:
            base=Path(tmp)/'packet';rebind005.prepare(root/'prepared004',base)
            q=Path(tmp)/'FIXTURE_QUOTA_NOT_PROVIDER.json'
            m.save(q,dict(status='ACT_MAINLINE002_TIME_QUOTA_VERIFIED_ADMISSION_PENDING',provider_verified=False,time_quota_verified=True,
                observed_epoch=time.time(),quota_seconds=dict(total_time_allowed=108000,time_used=14000,time_reserved=0),fixture=True))
            rebind005.freeze(base,q);req=m.request(base)
            self.assertEqual(req.dataset_data_sources,m.read(root/'prepared004/FROZEN.json')['inputs'])
            self.assertEqual(req.session_timeout_seconds,14400)
            self.assertNotEqual(m.read(base/'HOST_CONFIG.json')['context']['notebook_uuid'],m.read(root/'prepared004/HOST_CONFIG.json')['context']['notebook_uuid'])
            self.assertFalse((base/'grant').exists());self.assertFalse((base/'save').exists())

if __name__=='__main__':unittest.main()
