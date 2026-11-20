import io
import json
from pathlib import Path
import sys
import tarfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import uuid

import continuation_remote as wrapper
import test_restore_original_inputs as original


class ContinuationTests(original.RestoreTests):
    def test_preparation_dispatch_order_and_accepted_state(self):
        calls = []
        def execute(args, name, timeout):
            calls.append((name, list(map(str,args))))
            if '--execute' in args:
                # Simulates the worker result only; no claim of actual training.
                (self.root/'runs/cloud/RESULT.json').write_text(json.dumps({'status':'COMPLETE','step':250}))
                (self.root/'runs/cloud/BUDGET.json').write_text(json.dumps({'used':{'optimizer_updates':250}}))
        remote = SimpleNamespace(probe=lambda s:calls.append('probe'),check=lambda n:None,
            bounded=lambda n,fn,*args:fn(*args),write=original.STORAGE.write,
            commit=lambda *args:calls.append('commit'),execute=execute,
            read=lambda p:json.loads(Path(p).read_bytes()))
        (self.root/'LEASE.json').write_text(json.dumps({'stop_new_work_at':9999999999}))
        def environment(*args):
            self.assertEqual((self.root/'runs/cloud/BUDGET.json').read_bytes(), self.original_budget)
            calls.append('environment')
            return self.root/'venv/bin/python'
        with patch.dict(original.adapter.SOURCE,self.binding,clear=True):
            result = wrapper.deploy_continuation(self.factory(self.root),self.root,remote,
                original.PACKET, original.ENTRY, None, environment)
        self.assertEqual(result['step'],250)
        dispatched=[item for item in calls if isinstance(item,tuple)]
        self.assertEqual([item[0] for item in dispatched],['continuation_runtime_preflight','base0_train250_candidate250'])
        self.assertIn('--runtime',dispatched[0][1]);self.assertIn('--execute',dispatched[1][1])

    def test_environment_drift_blocks_worker(self):
        remote=SimpleNamespace(probe=lambda s:None,check=lambda n:None,
            bounded=lambda n,fn,*args:fn(*args),write=original.STORAGE.write,
            commit=lambda *args:None,execute=lambda *args:self.fail('worker dispatched'))
        def drift(*args):
            (self.root/'runs/cloud/BUDGET.json').write_text('{}')
        with patch.dict(original.adapter.SOURCE,self.binding,clear=True):
            with self.assertRaises((ValueError,KeyError)):
                wrapper.deploy_continuation(self.factory(self.root),self.root,remote,
                    original.PACKET,original.ENTRY,None,drift)


class EnvironmentTests(unittest.TestCase):
    def test_offline_recipe_preserves_frozen_observations(self):
        root = original.FIXTURES/uuid.uuid4().hex
        root.mkdir(parents=True)
        def write(name,value):
            (root/name).write_text(json.dumps(value))
        expected={'python':sys.version,'versions':{'fixture':'1'}}
        write('ENVIRONMENT.json',expected)
        bindings={k:dict(file_id=k,bytes=1,sha256='fixture') for k in
            ('environment','source','bootstrap','supplements','prior_environment_manifest')}
        write('INPUT_BINDINGS.json',bindings)
        prior={parent:bindings[key] for key,parent in [('environment','base_archive'),('source','source_archive'),('bootstrap','bootstrap'),('supplements','supplements')]}
        lock=b'fixture-lock';digest=original.hashlib.sha256(lock).hexdigest()
        prior['requirements']={'sha256':digest}
        wheel=b'x'
        write('BOOTSTRAP.json',dict(bytes=1,sha256=original.hashlib.sha256(wheel).hexdigest()))
        spec=dict(bytes=1,sha256='fixture',base_lock_sha256=digest,versions={'native':'1'})
        write('NATIVE_OVERLAY_SPEC.json',spec);write('NATIVE_OVERLAY_BINDING.json',spec)
        before={p.name:p.read_bytes() for p in root.iterdir()}
        def tar(path,items):
            with tarfile.open(path,'w') as archive:
                for name,data in items.items():
                    info=tarfile.TarInfo(name);info.size=len(data);archive.addfile(info,io.BytesIO(data))
        def fetch(binding,dest):
            if dest.name=='PARENT_ENVIRONMENT.json':dest.write_text(json.dumps(prior))
            elif dest.name=='environment.tar':tar(dest,{'linux_requirements.lock':lock})
            elif dest.name=='prior_supplements.tar':tar(dest,{'supplements/fixture.whl':b'x'})
            elif dest.name=='native_overlay.tar':tar(dest,{'requirements.lock':lock})
            else:dest.write_bytes(wheel)
            return {'fixture':True}
        calls=[]
        remote=SimpleNamespace(read=lambda p:json.loads(Path(p).read_bytes()),check=lambda n:None,
            bounded=lambda n,fn,*args:fn(*args),sha=original.PACKET.sha,write=original.STORAGE.write,
            execute=lambda args,name,timeout:calls.append((args,name)),commit=lambda *args:None)
        py=wrapper.restore_environment(root,remote,SimpleNamespace(fetch=fetch),SimpleNamespace(verify=lambda *args:None))
        self.assertEqual(py,root/'venv/bin/python')
        for name,content in before.items():self.assertEqual((root/name).read_bytes(),content)
        self.assertIn('restore_environment',[name for args,name in calls])
        self.assertIn('install_native_overlay',[name for args,name in calls])
        self.assertFalse(any('pilot_entry.py' in str(args) for args,name in calls))

    def test_actual_remote_main_retains_failure_closeout(self):
        root=original.FIXTURES/uuid.uuid4().hex;root.mkdir(parents=True)
        # Load the real envelope without importing provider or credentials.
        with patch.dict(sys.modules,{'api_storage':original.STORAGE,
                'log_manifest':SimpleNamespace(observe_logs=lambda *args:[])}):
            remote=original.adapter.load('fixture_remote_envelope',original.SAVED/'remote.py')
        remote.ROOT=root;events=[]
        remote.Storage=lambda unused:object()
        def failed(storage):events.append('deploy');raise ValueError('fixture preparation failure')
        remote.deploy=failed;remote.closeout=lambda storage:events.append('closeout')
        # remote.main changes process umask; restore caller's original value.
        import os
        old=os.umask(0o077)
        try:remote.main()
        finally:os.umask(old)
        self.assertEqual(events,['deploy','closeout'])
        result=json.loads((root/'FINAL.json').read_bytes())
        self.assertEqual(result['status'],'FAILED');self.assertEqual(result['closeout_status'],'COMPLETE')
        self.assertFalse((root/'HOST_OWNER.json').exists())


if __name__=='__main__':unittest.main()
