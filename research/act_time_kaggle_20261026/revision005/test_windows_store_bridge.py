"""Actual Windows locks + original Store, synthetic API and no credentials."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch
import uuid

from research.act_time_kaggle_20261026.revision005 import windows_store_bridge as bridge


class Reply:
    status_code = 200
    headers = {'Location':'https://www.googleapis.com/upload/drive/fake'}
    def close(self): pass
    def json(self): return self.body


class FakeAPI:
    def __init__(self, parent='fixture-parent'):
        self.posts=0; self.puts=0; self.raw=b''; self.properties={}; self.parent=parent
    def new_id(self): return 'fixture-object'
    def metadata(self, identity):
        if identity==self.parent:
            return dict(mimeType='application/vnd.google-apps.folder',appProperties={'doastra_line':'act_time'})
        return dict(size=len(self.raw),md5Checksum=hashlib.md5(self.raw).hexdigest(),
                    parents=[self.parent],appProperties=self.properties)
    def request(self, method, url, **kwargs):
        if method=='POST':
            self.posts+=1; self.properties=kwargs['json']['appProperties']
        elif method=='PUT': self.puts+=1; self.raw=kwargs['data']
        elif method=='GET':
            response=Reply()
            response.body=dict(self.metadata(self.parent),id=self.parent,ownedByMe=True)
            return response
        else: raise AssertionError('Unexpected fixture API call')
        return Reply()
    def verify_bytes(self, identity, sha, size):
        assert identity=='fixture-object' and hashlib.sha256(self.raw).hexdigest()==sha
        assert len(self.raw)==size
        return len(self.raw)


@unittest.skipUnless(os.name=='nt','Requires actual Windows kernel locking')
class WindowsBridgeTests(unittest.TestCase):
    def setUp(self):
        self.root=bridge.ROOT/'reports/act_time_kaggle_20261026/revision005/offline'/uuid.uuid4().hex
        self.root.mkdir(parents=True)
        self.tr=bridge.windows_transport()
    def test_native_dependencies_and_exporter_abi_without_export(self):
        self.assertEqual(bridge.dependency_check()['provider_calls'],0)
    def test_actual_cross_process_lock_and_release(self):
        path=self.root/'real.lock'
        code=('from pathlib import Path; from research.act_time_kaggle_20261026.revision005.windows_store_bridge import windows_transport; '
              't=windows_transport();\ntry:\n with t.lock(Path('+repr(str(path))+')): pass\n'
              'except BlockingIOError: raise SystemExit(23)\n')
        with self.tr.lock(path):
            child=subprocess.run([sys.executable,'-c',code],cwd=bridge.ROOT,capture_output=True,timeout=30)
            self.assertEqual(child.returncode,23,child.stderr.decode())
        child=subprocess.run([sys.executable,'-c',code],cwd=bridge.ROOT,capture_output=True,timeout=30)
        self.assertEqual(child.returncode,0,child.stderr.decode())
        self.assertTrue(path.exists())
    def test_original_bind_put_and_committed_reentry(self):
        api=FakeAPI(); private=self.root/'store'; store=self.tr.Store(api,private)
        manifest=dict(schema='doastra.drive.namespace.v1',line='act_time',parent_id='fixture-parent',
                      app_property_key='doastra_line',app_property_value='act_time')
        result=store.bind_namespace(manifest,'act_time')
        self.assertEqual(result['status'],'EXISTING_NAMESPACE_BOUND_NO_FOLDER_CREATE')
        self.assertEqual(self.tr.read(private/'namespaces.json')['act_time']['status'],'READY')
        source=self.root/'payload.json';source.write_bytes(b'{"synthetic":true}')
        sha=hashlib.sha256(source.read_bytes()).hexdigest()
        receipt=store.put(source,'act_time','fixture-generation',sha,1024)
        self.assertEqual((api.posts,api.puts),(1,1))
        reopened=bridge.windows_transport().Store(api,private)
        self.assertEqual(reopened.put(source,'act_time','fixture-generation',sha,1024),receipt)
        self.assertEqual((api.posts,api.puts),(1,1))
        state=self.tr.read(private/'uploads/act_time-fixture-generation.json')
        self.assertEqual(state['status'],'COMMITTED')
        self.assertFalse(list(private.rglob('*.pending')))
    def test_namespace_lock_refuses_second_writer(self):
        store=self.tr.Store(FakeAPI(),self.root/'store')
        manifest=dict(schema='doastra.drive.namespace.v1',line='act_time',parent_id='fixture-parent',
                      app_property_key='doastra_line',app_property_value='act_time')
        with self.tr.lock(store.private/'namespaces.lock'):
            with self.assertRaises(BlockingIOError): store.bind_namespace(manifest,'act_time')
        self.assertFalse((store.private/'namespaces.json').exists())
        store.bind_namespace(manifest,'act_time')
    def test_actual_prospective_host_setup_uses_native_store(self):
        from research.act_time_kaggle_20261026.revision005 import host
        config=dict(logical_base='/content/offline-only',launch_nonce=uuid.uuid4().hex)
        api=FakeAPI(host.PARENT)
        def fake_api(auth): api.auth=auth;return api
        with patch.object(bridge,'windows_transport',return_value=self.tr),patch.object(self.tr,'DriveAPI',side_effect=fake_api):
            mailbox=host.setup_host(config,self.root/'host-private',self.root/'never-read-synthetic-guard.json')
        self.assertEqual(mailbox.store.namespace('act_time'),host.PARENT)
        self.assertTrue((self.root/'host-private/store/namespaces.json').exists())
        self.assertEqual((api.posts,api.puts),(0,0))


if __name__=='__main__': unittest.main()
