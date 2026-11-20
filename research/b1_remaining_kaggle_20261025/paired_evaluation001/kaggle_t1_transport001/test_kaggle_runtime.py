"""Local proofs for the Kaggle adapter using a memory provider only.

No provider, credential, GPU or Kaggle API is touched.  The frozen protocol
modules are loaded read-only by path, exactly as the adapter does at runtime.
"""
import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import uuid
from pathlib import Path

from . import kaggle_runtime as runtime
from . import store_backend
from .contents import Contents, digest
from .relay import RelayTimeout

ROOT = Path(__file__).resolve().parents[4]
PROTOCOL_DIR = ROOT / 'reports/branch1_t1_confirm_r2_qual_20261021'


class Memory:
    def __init__(self):
        self.rows = {}
        self.puts = 0
        self.fail = False

    def put(self, key, raw):
        self.puts += 1
        if self.fail:
            raise OSError('uncertain PUT')
        if key in self.rows:
            raise ValueError('duplicate provider write')
        self.rows[key] = bytes(raw)
        return dict(sha256=digest(raw), bytes=len(raw))

    def get(self, key):
        if key not in self.rows:
            raise FileNotFoundError(key)
        return self.rows[key]


class Objects:
    pending = False

    def put(self, path, generation, cap):
        path = Path(path)
        return dict(tier='LOCAL_FIXTURE_FULL_BYTE_READBACK',
                    sha256=digest(path.read_bytes()), bytes=path.stat().st_size)


class Auth:
    def bearer(self, force=True):
        from datetime import datetime, timedelta, timezone
        return 'FIXTURE_NEW', datetime.now(timezone.utc) + timedelta(seconds=3600)


def load_protocol():
    previous = {name: sys.modules.get(name)
                for name in ('protocol', 'boundary', 'controller_offer')}
    loaded = {}
    for name in previous:
        spec = importlib.util.spec_from_file_location(name, PROTOCOL_DIR / (name + '.py'))
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        loaded[name] = module
    return loaded, previous


def restore(previous):
    for name, value in previous.items():
        if value is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = value


def receipt_for(packet):
    raw = Path(packet).read_bytes()
    value = hashlib.sha256(raw).hexdigest()
    return dict(status='SOURCE_ASSET_PROVIDER_FULL_SHA_COMMITTED',
                verified_bytes=len(raw), total_bytes=len(raw), errors=[], provider_writes=0,
                provider_receipt=dict(file_id='fixture_file', line='b1',
                    generation='fixture-' + value[:16], bytes=len(raw), sha256=value,
                    tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK'))


def notebook_value():
    receipt = json.loads(runtime.ACCEPTED_RECEIPT.read_bytes())
    context = dict(task_id='B1-PAIRED-EVAL-20261027',
                   endpoint='lotus30/b1-paired-20261028/version/1',
                   notebook_uuid=str(uuid.uuid4()),
                   source_packet_sha256=receipt['provider_receipt']['sha256'])
    return dict(packet='/kaggle/input/b1-paired-inputs-20261027/INPUT_PACKET.tar',
                code_root='/kaggle/input/b1-t1-code',
                adapter_dir='/kaggle/input/b1-t1-code/kaggle_t1_transport001',
                protocol_dir='/kaggle/input/b1-t1-code/reports/branch1_t1_confirm_r2_qual_20261021',
                work='/kaggle/working/b1_t1', remote='/b1', context=context,
                request_id='data_renew_001', relay_seconds=900, hard_seconds=1500,
                wait_seconds=10, max_child_seconds=1200,
                slot=dict(path='/kaggle/input/b1-private-exchange/access.json',
                          sha256='b' * 64),
                store_factory='b1_kaggle_store:open_store',
                store_config=dict(root='/kaggle/working/private'),
                binding=dict(endpoint=context['endpoint'],
                             execution_mode='KAGGLE_KERNEL_T1'),
                receipt=receipt)


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def worker_fixture(self, backend, endpoint='LOCAL_PROTOCOL_FIXTURE', hard=400):
        modules, previous = load_protocol()
        self.addCleanup(restore, previous)
        protocol = modules['protocol']
        worker = self.root / 'worker'
        (worker / 'private').mkdir(parents=True)
        slot = worker / 'private/access.json'
        protocol.immutable(slot, dict(access_token='FIXTURE_OLD',
            expires_at_epoch=time.time() + 1, scopes=sorted(protocol.SCOPES)))
        context = dict(task_id='B1-PAIRED-EVAL-20261027', endpoint=endpoint,
                       notebook_uuid=str(uuid.uuid4()),
                       source_packet_sha256='a' * 64)
        rid = 'data_renew_001'
        contents = Contents(backend, self.root / 'worker-journal', '/b1', context, rid)
        binding = dict(boundary_protocol=protocol.PROTOCOL, endpoint=endpoint,
                       hard_deadline_epoch=time.time() + hard,
                       execution_mode='LOCAL_PROTOCOL_FIXTURE')
        return dict(modules=modules, protocol=protocol, worker=worker, slot=slot,
                    context=context, request_id=rid, contents=contents,
                    binding=binding, state=dict(opened_root=None,
                                                scientific_write_inflight=False,
                                                credential_renewals=0),
                    campaign=dict(credential_required_validity_seconds=1290,
                                  credential_wait_seconds=10))

    def test_correctly_hashed_input_then_full_handshake(self):
        packet = self.root / 'INPUT_PACKET.tar'
        packet.write_bytes(b'B1-FIXTURE-PACKET\n' * 1000)
        receipt = receipt_for(packet)
        verified = runtime.verify_input(packet, receipt)
        self.assertEqual(verified['status'], 'INPUT_PACKET_VERIFIED')
        self.assertEqual(verified['bytes'], packet.stat().st_size)
        self.assertEqual(verified['sha256'], receipt['provider_receipt']['sha256'])
        self.assertEqual(verified['sha256'], hashlib.sha256(packet.read_bytes()).hexdigest())
        backend = Memory()
        fixture = self.worker_fixture(backend)
        host = self.root / 'host'
        host.mkdir()
        host_contents = Contents(backend, self.root / 'host-journal', '/b1',
                                 fixture['context'], fixture['request_id'])
        outcome = {}

        def worker():
            try:
                outcome['worker'] = runtime.worker_main(
                    fixture['worker'], fixture['state'], Objects(), fixture['binding'],
                    fixture['campaign'], fixture['contents'], PROTOCOL_DIR,
                    fixture['request_id'], time.time() + 25, modules=fixture['modules'])
            except BaseException as error:
                outcome['worker_error'] = error

        def controller():
            try:
                outcome['host'] = runtime.host_main(
                    host_contents, host, fixture['binding'], Auth(), PROTOCOL_DIR,
                    host / 'private', fixture['request_id'], time.time() + 25,
                    modules=fixture['modules'])
            except BaseException as error:
                outcome['host_error'] = error

        threads = [threading.Thread(target=worker), threading.Thread(target=controller)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(27)
        self.assertFalse(any(thread.is_alive() for thread in threads))
        self.assertNotIn('worker_error', outcome, repr(outcome.get('worker_error')))
        self.assertNotIn('host_error', outcome, repr(outcome.get('host_error')))
        self.assertEqual(outcome['worker']['status'], 'ACTIVE_CONFIRMED')
        self.assertEqual(outcome['host']['status'], 'CANDIDATE_READBACK_ONLY')
        self.assertTrue((host / 'private' / 'CONFIRM_data_renew_001.json').is_file())
        self.assertEqual(fixture['state']['credential_renewals'], 1)

    def test_sha_mismatch_rejected_before_handshake(self):
        packet = self.root / 'INPUT_PACKET.tar'
        packet.write_bytes(b'B1-FIXTURE-PACKET\n' * 100)
        receipt = receipt_for(packet)
        receipt['provider_receipt']['sha256'] = 'f' * 64
        backend = Memory()
        with self.assertRaises(ValueError):
            runtime.verify_input(packet, receipt)
        self.assertEqual(backend.puts, 0)
        wrong_size = receipt_for(packet)
        wrong_size['total_bytes'] = wrong_size['verified_bytes'] + 1
        with self.assertRaises(ValueError):
            runtime.verify_input(packet, wrong_size)
        rejected = receipt_for(packet)
        rejected['status'] = 'UNKNOWN'
        with self.assertRaises(ValueError):
            runtime.verify_input(packet, rejected)
        self.assertEqual(backend.puts, 0)
        self.assertFalse((self.root / 'worker').exists())

    def test_deadline_expiry_is_terminal_and_not_replayed(self):
        backend = Memory()
        fixture = self.worker_fixture(backend)
        with self.assertRaises(RelayTimeout):
            runtime.worker_main(fixture['worker'], fixture['state'], Objects(),
                                fixture['binding'], fixture['campaign'],
                                fixture['contents'], PROTOCOL_DIR,
                                fixture['request_id'], time.time() + 1.5,
                                modules=fixture['modules'])
        self.assertEqual(backend.puts, 1)
        rows = dict(backend.rows)
        with self.assertRaises(RelayTimeout):
            runtime.worker_main(fixture['worker'], fixture['state'], Objects(),
                                fixture['binding'], fixture['campaign'],
                                fixture['contents'], PROTOCOL_DIR,
                                fixture['request_id'], time.time() + 2,
                                modules=fixture['modules'])
        self.assertEqual(backend.puts, 1)
        self.assertEqual(backend.rows, rows)
        with self.assertRaises(fixture['modules']['boundary'].BoundaryFailure):
            fixture['modules']['boundary'].ensure(
                fixture['worker'], fixture['state'], Objects(), fixture['binding'],
                fixture['campaign'], request_id=fixture['request_id'])
        (fixture['worker'] / 'STOP').touch()
        time.sleep(0.3)

    def test_uncertain_put_is_never_replayed(self):
        backend = Memory()
        fixture = self.worker_fixture(backend)
        backend.fail = True
        with self.assertRaises(OSError):
            runtime.worker_main(fixture['worker'], fixture['state'], Objects(),
                                fixture['binding'], fixture['campaign'],
                                fixture['contents'], PROTOCOL_DIR,
                                fixture['request_id'], time.time() + 2,
                                modules=fixture['modules'])
        self.assertEqual(backend.puts, 1)
        backend.fail = False
        with self.assertRaises(FileExistsError):
            runtime.worker_main(fixture['worker'], fixture['state'], Objects(),
                                fixture['binding'], fixture['campaign'],
                                fixture['contents'], PROTOCOL_DIR,
                                fixture['request_id'], time.time() + 2,
                                modules=fixture['modules'])
        self.assertEqual(backend.puts, 1)
        (fixture['worker'] / 'STOP').touch()
        time.sleep(0.3)

    def test_private_log_copy_preserves_bytes_after_nonzero_child(self):
        private, logs = self.root / 'private', self.root / 'logs'
        private.mkdir()
        script = ("import sys\n"
                  "open(sys.argv[1], 'wb').write(bytes(range(256)) * 7)\n"
                  "open(sys.argv[2], 'wb').write(b'worker failed\\r\\n\\x00\\xff')\n"
                  "raise SystemExit(7)\n")
        process = subprocess.run([sys.executable, '-B', '-c', script,
                                  str(private / 'boot.log'), str(private / 'worker.log')],
                                 check=False, timeout=60)
        self.assertEqual(process.returncode, 7)
        copied = runtime.copy_logs(private, logs,
                                   names=('boot.log', 'worker.log', 'missing.log'))
        self.assertEqual([row['status'] for row in copied],
                         ['COPIED', 'COPIED', 'ABSENT'])
        for name in ('boot.log', 'worker.log'):
            source = (private / name).read_bytes()
            target = (logs / name).read_bytes()
            self.assertEqual(source, target)
            row = [item for item in copied if item['name'] == name][0]
            self.assertEqual(row['bytes'], len(source))
            self.assertEqual(row['sha256'], hashlib.sha256(source).hexdigest())

    def test_probe_requires_full_provider_readback(self):
        class Store:
            tier = 'PROVIDER_API_FULL_BYTE_SHA256_READBACK'

            def put(self, source, line, key, sha, size):
                raw = Path(source).read_bytes()
                self.assert_fields = (line, key, sha, size, len(raw))
                return dict(parent_id=store_backend.PARENT, line=store_backend.LINE,
                            generation=key, sha256=sha, bytes=size, tier=self.tier,
                            file_id='probe_file')

        probe = self.root / 'T1_PROBE_data_renew_001.json'
        probe.write_bytes(b'{"request_id": "data_renew_001"}\n')
        objects = runtime.ProbeObjects(Store())
        result = objects.put(probe, 'b1-kernel-free-data_renew_001-abc', 8192)
        self.assertEqual(result['tier'], 'PROVIDER_API_FULL_BYTE_SHA256_READBACK')
        self.assertEqual(result['bytes'], probe.stat().st_size)
        with self.assertRaises(FileExistsError):
            objects.put(probe, 'b1-kernel-free-data_renew_001-abc', 8192)
        bad = Store()
        bad.tier = 'LOCAL_FIXTURE_FULL_BYTE_READBACK'
        probe2 = self.root / 'T1_PROBE_data_renew_002.json'
        probe2.write_bytes(b'small\n')
        with self.assertRaises(ValueError):
            runtime.ProbeObjects(bad).put(probe2, 'b1-kernel-free-data_renew_002-def', 8192)

    def test_notebook_is_nbformat4_bounded_and_never_resubmits(self):
        value = notebook_value()
        result = runtime.build_notebook(value, self.root / 'kernel.ipynb')
        self.assertEqual(result['status'], 'NOTEBOOK_DRAFT_WRITTEN_NOT_SUBMITTED')
        notebook = json.loads((self.root / 'kernel.ipynb').read_bytes())
        self.assertEqual(notebook['nbformat'], 4)
        self.assertGreaterEqual(notebook['nbformat_minor'], 4)
        self.assertEqual(notebook['metadata']['kernelspec']['name'], 'python3')
        text = ''
        for cell in notebook['cells']:
            if cell['cell_type'] == 'code':
                source = ''.join(cell['source'])
                compile(source, cell['id'], 'exec')
                text += source
        self.assertEqual(text.count('subprocess.run('), 1)
        self.assertIn('check=False', text)
        self.assertIn('TimeoutExpired', text)
        self.assertIn('READY.json', text)
        self.assertIn('RESULT.json', text)
        self.assertIn('no_replay=True', text)
        self.assertIn('resubmitted=False', text)
        compile(runtime.WORKER_ENTRY, 'worker_entry', 'exec')
        self.assertIn('CHILD_INTENT_EXISTS_NO_REPLAY', runtime.WORKER_ENTRY)

    def test_notebook_refuses_invalid_configuration(self):
        value = notebook_value()
        cases = [
            dict(value, packet='/kaggle/working/INPUT_PACKET.tar'),
            dict(value, context=dict(value['context'], source_packet_sha256='c' * 64)),
            dict(value, relay_seconds=float('nan')),
            dict(value, hard_seconds=value['relay_seconds'] + 10),
            dict(value, binding=dict(value['binding'],
                                     execution_mode='LOCAL_PROTOCOL_FIXTURE')),
            dict(value, slot=dict(path='/kaggle/working/access.json', sha256='b' * 64)),
        ]
        target = self.root / 'refused.ipynb'
        for broken in cases:
            with self.assertRaises(ValueError):
                runtime.build_notebook(broken, target)
            self.assertFalse(target.exists())
        runtime.build_notebook(value, target)
        with self.assertRaises(FileExistsError):
            runtime.build_notebook(value, target)


if __name__ == '__main__':
    unittest.main()
