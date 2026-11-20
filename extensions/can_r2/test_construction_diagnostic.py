"""Actual local I/O and fake process results only; never launches a VM/native model."""
from pathlib import Path
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import time
import unittest
from unittest.mock import patch
from types import SimpleNamespace as NS

from extensions.can_r2 import construction_supervisor as supervisor
from extensions.can_r2.construction_closeout import audit_archive
from extensions.can_r2 import construction_closeout as closeout
from extensions.can_r2 import construction_control as control

ROOT=Path(__file__).resolve().parents[2]


@unittest.skipUnless(sys.platform=='linux','Uses actual Linux PID creation identity for process fixtures')
class ConstructionLifecycleTests(unittest.TestCase):
    def run_fixture(self,first_fatal,fail_condition_sync=False):
        with tempfile.TemporaryDirectory(dir=ROOT/'.runtime') as folder:
            base=Path(folder);(base/'SOURCE_PACKAGE.tar.gz').write_bytes(b'fixture source only');drive=base/'drive';drive.mkdir()
            c=dict(job='CAN_CONSTRUCTION_CRASH_DIAGNOSTIC_V1',source_files={},engineering_seed=42,restore_deadline_epoch=time.time()+100,stop_new_native_epoch=time.time()+200,sync_deadline_epoch=time.time()+300,release_trigger_epoch=time.time()+400,drive_run_root=str(drive),output_bytes=1024**2)
            raw=json.dumps(c).encode();(base/'NATIVE_CONTRACT.json').write_bytes(raw);calls=[]
            class FakePublicDrive:
                def __init__(self,*args,**kwargs):pass
                def put(self,path,generation,deadline):
                    if fail_condition_sync and generation.endswith('condition_A'):raise RuntimeError('Controlledproviderfailure')
                    path=Path(path)
                    return dict(status='PROVIDER_API_COMMITTED',provider_readback=True,tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK',bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),file_id=generation,parent_id='fixture-can-parent')
            def fake_probe(*args):
                (base/'STORAGE_PROBE.json').write_text('{"status":"CURRENT_VM_PROVIDER_STORAGE_PROBE_PASS","receipt":{"provider_readback":true}}')
            class FakeProcess:
                def __init__(self,args,**kwargs):
                    calls.append(args);self.pid=os.getpid();self.returncode=0
                    script=' '.join(args)
                    if 'construction_restore.py' in script:(base/'ENVIRONMENT_RESTORED.json').write_text('{"fixture":true}')
                    elif 'construction_worker.py' in script:
                        mode=args[-1];out=base/'conditions'/mode;out.mkdir(parents=True)
                        if first_fatal and mode=='A':self.returncode=-11
                        else:(out/'RESULT.json').write_text(json.dumps(dict(status='CONSTRUCTION_CONDITION_PASS',mode=mode,native_counts=None,fixture_only=True)))
                    else:raise AssertionError('Unexpected subprocess; no real processes permitted')
                def poll(self):return self.returncode
                def terminate(self):raise AssertionError('Fixture unexpectedly attempted termination')
                def wait(self,timeout=None):return self.returncode
            with patch.dict(supervisor.os.environ,{'CAN_NATIVE_CONTRACT_SHA256':hashlib.sha256(raw).hexdigest()}),patch.object(supervisor.subprocess,'Popen',FakeProcess),patch.object(supervisor,'PublicDrive',FakePublicDrive),patch.object(supervisor,'storage_probe',fake_probe):supervisor.main(base)
            outcome=json.loads((base/'SUPERVISOR_RESULT.json').read_text())['outcome']
            modes=[x[-1] for x in calls if 'construction_worker.py' in ' '.join(x)]
            self.assertEqual(modes,['A'] if first_fatal or fail_condition_sync else ['A','B','C'])
            if fail_condition_sync:
                self.assertEqual(outcome['status'],'DIAGNOSTIC_SUPERVISOR_ERROR_OR_UNKNOWN')
                self.assertEqual([x['mode'] for x in outcome['conditions']],['A'])
                self.assertEqual(outcome['conditions'][0]['synchronization'],'LOCAL_COMPLETE_UNSYNCED')
            else:
                self.assertEqual(outcome['not_run'],['B','C'] if first_fatal else [])
                self.assertEqual(outcome['status'],'DIAGNOSTIC_STOPPED_FIRST_NONPASS' if first_fatal else 'DIAGNOSTIC_ALL_THREE_NONREPRODUCED')
            receipt=json.loads((base/'final_DRIVE_RECEIPT.json').read_text())
            verified=audit_archive(base/'final.tar',receipt)
            self.assertGreater(verified['files'],0)
            self.assertTrue(json.loads((base/'OWNER_EXIT.json').read_text())['no_more_native'])
            self.assertEqual(json.loads((base/'PERSISTENCE_RESULT.json').read_text())['status'],'PROVIDER_FULL_READBACK_COMPLETE')
            self.assertFalse(any('flush_and_unmount' in ' '.join(x) for x in calls))

    def test_fatal_A_is_saved_then_B_and_C_are_not_launched(self):self.run_fixture(True)
    def test_three_successes_are_nonreproduction_not_native_qualification(self):self.run_fixture(False)
    def test_provider_failure_preserves_A_attempt_and_prevents_B(self):self.run_fixture(False,True)


class EvidenceTests(unittest.TestCase):
    def test_missing_resource_grant_never_calls_owned_cli(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.runtime') as folder,patch.object(control,'REPORT',Path(folder)),patch.object(control,'call',side_effect=AssertionError('No CLI call without resource grant')):
            with self.assertRaises(FileNotFoundError):control.freeze()

    def test_valid_hash_with_unsafe_member_is_not_accepted(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.runtime') as folder:
            p=Path(folder)/'unsafe.tar'
            with tarfile.open(p,'w') as t:
                for name,data in [('../../outside',b'fixture'),('EVIDENCE_MANIFEST.json',b'{}')]:
                    info=tarfile.TarInfo(name);info.size=len(data);t.addfile(info,io.BytesIO(data))
            receipt=dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
            with self.assertRaisesRegex(ValueError,'Unsafe'):audit_archive(p,receipt)


@unittest.skipUnless(sys.platform=='linux','Closeout uses official Linux client only')
class PassiveCloseoutTests(unittest.TestCase):
    def test_worker_import_is_lightweight_and_association_reads_python_identity_only(self):
        from extensions.can_r2.construction_worker import association
        self.assertNotIn('mujoco',sys.modules)
        self.assertNotIn('robosuite',sys.modules)
        model=object();data=object();sim=NS(model=NS(_model=model),data=NS(_data=data))
        value=association(NS(sim=sim))
        self.assertEqual(value['model'],id(model));self.assertEqual(value['data'],id(data))

    def test_terminal_contents_capture_requests_early_release_without_kernel_or_stop(self):
        import colab_cli.contents as official_contents
        import requests
        with tempfile.TemporaryDirectory(dir=ROOT/'.runtime') as folder:
            root=Path(folder);report=root/'report';report.mkdir();(root/'.runtime').mkdir()
            endpoint='fixture-own-endpoint';binding=dict(session=closeout.SESSION,owner_chat='fixture-owner',endpoint=endpoint,allocation_epoch=time.time())
            (report/'CPU_BINDING.json').write_text(json.dumps(binding))
            archive=root/'fixture.tar';content=b'{"fixture":true}'
            manifest={'fixture.json':dict(bytes=len(content),sha256=hashlib.sha256(content).hexdigest())}
            with tarfile.open(archive,'w') as t:
                for name,raw in [('fixture.json',content),('EVIDENCE_MANIFEST.json',json.dumps(manifest).encode())]:
                    info=tarfile.TarInfo(name);info.size=len(raw);t.addfile(info,io.BytesIO(raw))
            receipt=dict(bytes=archive.stat().st_size,sha256=hashlib.sha256(archive.read_bytes()).hexdigest())
            metadata={'OWNER_EXIT.json':dict(no_more_native=True,final_sync=True),'PERSISTENCE_RESULT.json':dict(status='PROVIDER_FULL_READBACK_COMPLETE'),'final_DRIVE_RECEIPT.json':receipt}
            actions=[]
            class FakeContents:
                def __init__(self,session):self.session=session
                def list_dir(self,path):
                    if path!='/content/doastra_can_construction_diag_v1':raise AssertionError('Use the same absolute filesystem path as the qualified official CLI transfer')
                    actions.append('list');return dict(content=[dict(name=n) for n in metadata])
                def _request(self,method,path,params=None):
                    self_name=path.rsplit('/',1)[-1];actions.append(method);return dict(format='text',content=json.dumps(metadata[self_name]))
                def download(self,remote,local):
                    if remote!='/content/doastra_can_construction_diag_v1/final.tar':raise AssertionError('Wrong remote final evidence path')
                    actions.append('download');Path(local).write_bytes(archive.read_bytes())
            state=NS(get_session=lambda name:NS(endpoint=endpoint),client=NS(list_assignments=lambda:[NS(endpoint=endpoint)]))
            cli=NS(OWNER='fixture-owner',configure=lambda:state,owned_dns=lambda *a:None,redact=lambda x:x)
            spec=NS(loader=NS(exec_module=lambda module:None))
            with patch.object(closeout,'ROOT',root),patch.object(closeout,'REPORT',report),patch.object(closeout.importlib.util,'spec_from_file_location',return_value=spec),patch.object(closeout.importlib.util,'module_from_spec',return_value=cli),patch.object(official_contents,'ContentsClient',FakeContents),patch.object(requests,'request',requests.request),patch.object(requests.sessions.Session,'request',requests.sessions.Session.request),patch.object(sys,'argv',list(sys.argv)):
                closeout.main()
            self.assertIn('download',actions)
            self.assertEqual(json.loads((report/'RAW_FINAL_VERIFICATION.json').read_text())['status'],'FINAL_ARCHIVE_AND_EVERY_MEMBER_BYTE_VERIFIED')
            self.assertTrue(json.loads((report/'RELEASE_READY.json').read_text())['no_more_native'])
            self.assertFalse((report/'RELEASE_COMMAND.json').exists())


if __name__=='__main__':unittest.main(verbosity=2)
