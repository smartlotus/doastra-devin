"""Provider fixture only; actual Linux owner/VM/HTTP-isolation processes."""
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
import uuid

from research.can_kaggle_20261026.owner027 import adapter as a

REPORT = Path(__file__).resolve().parents[3]/'reports/can_kaggle_20261026/owner027'


class Response:
    def __init__(self, value): self.value = value
    def json(self): return self.value
    def close(self): pass


class FixtureDriveAPI:
    """Disk simulates remote Drive in tests ONLY; production uses real DriveAPI."""
    def __init__(self, root): self.root = Path(root)
    def new_id(self): return uuid.uuid4().hex
    def request(self, method, url, **kwargs):
        if method == 'POST':
            data = kwargs['json']; a.write(self.root/(data['id']+'.json'), data)
            return Response(data)
        if method == 'PATCH':
            identifier = url.rsplit('/', 1)[1]
            (self.root/(identifier+'.media')).write_bytes(kwargs['data'])
            return Response({})
        if method == 'GET' and url == a.API+'files':
            values = []
            for path in self.root.glob('*.json'):
                data = a.read(path); media = path.with_suffix('.media')
                raw = media.read_bytes() if media.exists() else b''
                data.update(size=str(len(raw)), sha256Checksum=hashlib.sha256(raw).hexdigest())
                values.append(data)
            return Response({'files':values})
        raise AssertionError('Unexpected provider operation')
    def verify_bytes(self, identifier, digest, max_bytes, output=None):
        raw = (self.root/(identifier+'.media')).read_bytes()
        if len(raw) > max_bytes or hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError('Corrupt fixture media')
        if output is not None: output.write(raw)
        return len(raw)


class FixtureProvider:
    def __init__(self, root): self.root = Path(root)
    def status(self, binding, deadline):
        return dict(queried_ref=binding['submission_id']+'/'+binding['submission_version'],
            response={'status':'COMPLETE' if (self.root/'terminal').exists() else 'RUNNING'},
            evidence_tier='FIXTURE_NOT_PROVIDER')
    def outputs(self, binding, destination, deadline):
        return {'status':'FIXTURE_OUTPUT_ONLY_NOT_PROVIDER','exact_version':binding['submission_version']}


def owner_main(config):
    config = Path(config); root = config.parent
    b = a.read(config)
    mailbox = a.DriveMailbox(FixtureDriveAPI(root/'drive'), 'fixture_can_folder', b['channel'], root/'owner_journal')
    a.run_owner(b, mailbox, FixtureProvider(root), root/'external_owner', poll_seconds=.05)


class Tests(unittest.TestCase):
    def setUp(self):
        REPORT.mkdir(parents=True, exist_ok=True)
        self.root = Path(tempfile.mkdtemp(prefix='fixture_', dir=REPORT))
        (self.root/'drive').mkdir()
        now = time.time()
        self.contract = dict(endpoint='fixture-kaggle/can/7', restore_deadline_epoch=now+12,
            release_trigger_epoch=now+16, hard_deadline_epoch=now+20)
        self.clock = dict(submitted_at_epoch=now-1, total_seconds=21, native_seconds_cap=605)
        self.submission = dict(ref='/code/fixture/can', kernelId=42, versionNumber=7)
        self.b = a.bind(self.submission, self.clock, self.contract, 'a'*64)
        self.mb = a.DriveMailbox(FixtureDriveAPI(self.root/'drive'), 'fixture_can_folder', self.b['channel'], self.root/'vm_journal')
        self.vm = a.VMController(self.b, self.mb, poll_seconds=.05)

    def start_detached(self):
        config = self.root/'BINDING_FIXTURE.json'; a.write(config, self.b)
        # This launcher is a separate process and exits before VM sends challenge.
        launcher = """import subprocess,sys,json
from pathlib import Path
p=Path(sys.argv[1]); log=open(p.parent/'OWNER_PROCESS.log','wb')
child=subprocess.Popen([sys.executable,'-B','-m','research.can_kaggle_20261026.owner027.test_adapter','--owner',str(p)],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
print(child.pid)
"""
        result = subprocess.run([sys.executable,'-B','-c',launcher,str(config)], capture_output=True,text=True,timeout=3)
        self.assertEqual(result.returncode, 0, result.stderr)
        pid = int(result.stdout)
        a.write(self.root/'LAUNCHER_EXITED.json', {'launcher_exitcode':result.returncode, 'owner_pid':pid,
            'provider':'FIXTURE', 'owner_survives_launcher': 'CHECKED_BY_SUBSEQUENT_CHALLENGE'})
        for _ in range(60):
            if (self.root/'external_owner/OWNER.json').exists(): break
            time.sleep(.05)
        self.assertTrue((self.root/'external_owner/OWNER.json').exists())
        return pid

    def wait_return(self):
        path = self.root/'external_owner/RETURN.json'
        for _ in range(120):
            if path.exists(): return a.read(path)
            time.sleep(.05)
        self.fail('Owner did not finish bounded closeout')

    def test_detached_owner_challenge_closeout_terminal_not_release(self):
        self.start_detached()
        # VM starts with contract/namespace only, not the post-submit response.
        vm = a.RemoteVMController(FixtureDriveAPI(self.root/'drive'), 'fixture_can_folder', poll_seconds=.05)
        receipt = vm.prepare(base=self.root, contract=self.contract, contract_sha256='a'*64)
        self.assertEqual(receipt['status'], 'EXACT_SESSION_EXTERNAL_OWNER_BOUND')
        nonce = receipt['nonce']
        self.assertTrue((self.root/'external_owner'/(nonce+'.request.json')).exists())
        self.assertTrue((self.root/'DISCOVERED_BINDING027.json').exists())
        closeout = vm.request_closeout(base=self.root, contract=self.contract, contract_sha256='a'*64,
            outcome={'status':'FIXTURE_NATIVE_NOT_EXECUTED'})
        self.assertEqual(closeout['status'], 'EXACT_SESSION_CLOSEOUT_REQUEST_ACCEPTED')
        (self.root/'terminal').write_text('FIXTURE provider terminal')
        result = self.wait_return()
        self.assertTrue(result['same_version_terminal_observed'])
        self.assertFalse(result['resource_release_verified'])
        self.assertEqual(result['status'], 'RESOURCE_RELEASE_UNCONFIRMED')
        self.assertTrue(result['task_url'].endswith('/fixture/can/versions/7'))

    def test_dead_owner_cannot_reuse_old_ack(self):
        pid = self.start_detached()
        self.vm.prepare(base=self.root, contract=self.contract, contract_sha256='a'*64)
        # Only this test's explicitly created owner, never an arbitrary PID.
        self.assertEqual(a.read(self.root/'external_owner/OWNER.json')['pid'], pid)
        os.kill(pid, 9)
        before = time.time()
        with self.assertRaises(TimeoutError):
            self.vm.exchange('PREPARE', time.time()+2)
        self.assertLess(time.time()-before, 2.2)
        self.assertGreaterEqual(len(list((self.root/'vm_journal').glob('*.committed.json'))), 2)

    def test_no_owner_rejects_and_retains_remote_request(self):
        with self.assertRaises(TimeoutError):
            self.vm.exchange('PREPARE', time.time()+2)
        self.assertEqual(len(list((self.root/'vm_journal').glob('*.intent.json'))), 1)
        self.assertEqual(len(list((self.root/'drive').glob('*.media'))), 1)

    def test_binding_response_and_budget_rejections(self):
        with self.assertRaises(KeyError): a.bind({}, self.clock, self.contract, 'a'*64)
        with self.assertRaises(ValueError):
            a.bind(self.submission, dict(self.clock, total_seconds=2), self.contract, 'a'*64)
        with self.assertRaises(ValueError):
            a.bind(self.submission, dict(self.clock, native_seconds_cap=606), self.contract, 'a'*64)
        for key in ('invalidDatasetSources','invalid_dataset_sources','invalidKernelSources','invalid_kernel_sources',
                    'invalidModelSources','invalid_model_sources','invalidCompetitionSources','invalid_competition_sources',
                    'invalidTags','invalid_tags'):
            with self.subTest(key=key), self.assertRaises(ValueError):
                a.bind(dict(self.submission, **{key:['invalid']}), self.clock, self.contract, 'a'*64)
        self.assertNotIn('session_id', self.b)
        self.assertEqual(self.b['submission_version'], '7')

    def test_exact_version_query_not_latest(self):
        class Provider(a.KaggleReadOnly):
            def operation(inner, code, args, deadline):
                self.assertEqual(args, ['fixture/can/7'])
                return {'status':'complete'}
        row, status = a.observed_status(Provider(interpreter=sys.executable, cwd=str(self.root)), self.b, time.time()+5)
        self.assertEqual(status, 'COMPLETE')
        class Wrong:
            def status(inner, binding, deadline): return dict(queried_ref='fixture/can',response={'status':'COMPLETE'})
        with self.assertRaises(ValueError): a.observed_status(Wrong(), self.b, time.time()+5)

    def test_outer_timeout_stops_blocking_network_process(self):
        before = time.time()
        with self.assertRaises(TimeoutError):
            a.bounded(lambda: time.sleep(60), time.time()+2)
        self.assertLess(time.time()-before, 2.2)
        self.assertFalse(a.multiprocessing.active_children())

    def test_wrong_binding_ack_is_rejected(self):
        class WrongMailbox:
            def put(inner, value, deadline):
                inner.value = value
                return {'evidence_reference':'drive:fixture_request'}
            def list(inner, deadline):
                value = dict(inner.value, kind='PREPARE_ACK', submission_version='8',
                    external_owner_id='fixture', observed_at_epoch=time.time(),
                    request_reference='drive:fixture_request')
                return [{'value':value,'evidence_reference':'drive:fixture_ack'}]
        with self.assertRaises(ValueError):
            a.VMController(self.b, WrongMailbox()).exchange('PREPARE', time.time()+3)

    def test_query_unknown_owner_closes_unconfirmed(self):
        class UnknownProvider:
            def status(inner, binding, deadline): raise RuntimeError('FIXTURE unavailable')
        nonce = uuid.uuid4().hex
        self.mb.put(dict(self.b, kind='PREPARE', nonce=nonce, created_at_epoch=time.time()), time.time()+5)
        result = a.run_owner(self.b, self.mb, UnknownProvider(), self.root/'unknown_owner', poll_seconds=.05)
        self.assertEqual(result['status'], 'RESOURCE_RELEASE_UNCONFIRMED')
        self.assertFalse(result['same_version_terminal_observed'])
        self.assertEqual(result['error_type'], 'RuntimeError')

    def test_mailbox_rejects_corrupted_readback(self):
        class Corrupt(FixtureDriveAPI):
            def verify_bytes(inner, identifier, digest, max_bytes, output=None):
                output.write(b'{}')
                return 2
        mailbox = a.DriveMailbox(Corrupt(self.root/'drive'), 'fixture_can_folder', self.b['channel'], self.root/'corrupt_journal')
        with self.assertRaises(RuntimeError):
            mailbox.put(dict(kind='PREPARE',nonce=uuid.uuid4().hex),time.time()+5)
        self.assertEqual(len(list((self.root/'corrupt_journal').glob('*.committed.json'))),0)

    def test_explicit_windows_provider_command_and_failure(self):
        # Dummy executable is never run. Assert exact invocation through fixture runner.
        exe = self.root/'python.exe'; exe.write_text('FIXTURE_NOT_EXECUTABLE')
        commands = []
        def runner(cmd, **kwargs):
            commands.append((cmd,kwargs))
            return subprocess.CompletedProcess(cmd,0,'{"status":"complete"}','')
        provider = a.KaggleReadOnly(interpreter=str(exe),cwd='C:\\Users\\28389\\Desktop\\doastraforgpt',runner=runner)
        provider.status(self.b,time.time()+4)
        cmd,kwargs = commands[0]
        self.assertEqual(cmd[0],str(exe))
        self.assertEqual(cmd[4],'C:\\Users\\28389\\Desktop\\doastraforgpt')
        self.assertEqual(cmd[5],'fixture/can/7')
        self.assertIn('os.chdir(sys.argv.pop(1))',cmd[3])
        self.assertLessEqual(kwargs['timeout'],3)
        self.assertEqual(provider.provider_path('/mnt/c/test/output'),'C:\\test\\output')
        with self.assertRaises(ValueError): provider.provider_path('/home/test/output')
        provider.runner = lambda *args,**kw: subprocess.CompletedProcess(args[0],1,'','private error')
        with self.assertRaisesRegex(RuntimeError,'Provider read-only operation unknown'):
            provider.status(self.b,time.time()+4)
        with self.assertRaises(TimeoutError): provider.status(self.b,time.time())


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--owner': owner_main(sys.argv[2])
    else: unittest.main()
