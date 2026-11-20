import json
from pathlib import Path
import tempfile
import types
import unittest
import threading
import time
from unittest.mock import patch
from research.pusht_formal_act_20261024.portable_unit import access_boundary as ab
from research.pusht_formal_act_20261024.portable_unit.manifest import atomic, sha
from research.pusht_formal_act_20261024.portable_unit.provider_persistence import Publisher, PersistenceUncertain


class BoundaryTests(unittest.TestCase):
    def setUp(self):
        self.scratch = Path(__file__).resolve().parents[3]/'.runtime/formal_act_20261024_tests'
        self.scratch.mkdir(parents=True, exist_ok=True)

    def test_exact_completed_sequence_and_reject_unconfirmed(self):
        with tempfile.TemporaryDirectory(dir=self.scratch) as tmp:
            base = Path(tmp); access = base / 'access.json'
            atomic(access, dict(expires_at_epoch=9999999999, access_token='fixture'))
            context = dict(task_id='fixture', endpoint='one')
            boundary = types.SimpleNamespace(base=base, context=context, access=access, sequence=0)
            request = dict(context, request_id='boundary_7')
            atomic(base/'ACCESS_REQUEST.json', request)
            with self.assertRaises(FileNotFoundError): ab.restore_sequence(boundary)
            proof = dict(request, sha256=sha(access), expires_at_epoch=9999999999)
            atomic(base/'SELECTED_boundary_7.json', dict(proof, status='SELECTED_AFTER_CONFIRM'))
            atomic(base/'READY_boundary_7.json', proof)
            ab.restore_sequence(boundary)
            self.assertEqual(boundary.sequence, 7)
            atomic(access, dict(expires_at_epoch=9999999999, access_token='changed'), replace=True)
            with self.assertRaises(ValueError): ab.restore_sequence(boundary)

    def test_optimizer_boundary_is_not_inside_microbatches(self):
        with tempfile.TemporaryDirectory(dir=self.scratch) as tmp:
            calls = []
            b = types.SimpleNamespace(base=Path(tmp), inflight=False)
            def ensure():
                self.assertFalse(b.inflight); calls.append('renew')
            b.ensure = ensure
            def optimizer():
                for _ in range(4):
                    self.assertTrue(b.inflight); calls.append('forward')
                raise RuntimeError('optimizer failure')
            with self.assertRaises(RuntimeError): ab.update(b, optimizer)
            self.assertEqual(calls, ['renew'] + ['forward']*4)
            self.assertFalse(b.inflight)
            (b.base/'STOP').touch()
            with self.assertRaises(ab.ScopedStop): ab.update(b, optimizer)
            self.assertEqual(len(calls), 5)

    def test_exchange_failure_is_not_unknown_upload(self):
        with tempfile.TemporaryDirectory(dir=self.scratch) as tmp:
            root = Path(tmp); archive = root/'file'; archive.write_bytes(b'fixture')
            b = types.SimpleNamespace(inflight=False, ensure=lambda: (_ for _ in ()).throw(TimeoutError('no offer')))
            store = types.SimpleNamespace(private=root)
            p = Publisher(store, {'parent_id':'fixture'}, b)
            with self.assertRaises(TimeoutError): p.publish(archive, 'one')
            self.assertFalse(b.inflight)

    def test_upload_unknown_requires_original_stable_id(self):
        with tempfile.TemporaryDirectory(dir=self.scratch) as tmp:
            root = Path(tmp); archive = root/'file'; archive.write_bytes(b'fixture')
            b = types.SimpleNamespace(inflight=False, ensure=lambda: None)
            def put(*args):
                self.assertTrue(b.inflight)
                atomic(root/'uploads/mainline-one.json', dict(file_id='original-id'))
                raise TimeoutError('response lost')
            store = types.SimpleNamespace(private=root, bind_namespace=lambda *a: None, put=put)
            with self.assertRaises(PersistenceUncertain): Publisher(store, {'parent_id':'fixture'}, b).publish(archive, 'one')
            self.assertFalse(b.inflight)

    def test_stop_during_exchange_drains_then_only_closeout_can_continue(self):
        from research.pusht_formal_act_20261024.runtime_assets.boundary import WorkerBoundary, SCOPES
        with tempfile.TemporaryDirectory(dir=self.scratch) as tmp:
            base = Path(tmp); (base/'private').mkdir()
            access = base/'private/access.json'
            atomic(access, dict(access_token='old-fixture', scopes=sorted(SCOPES), expires_at_epoch=time.time()+600))
            candidate = base/'private/candidate.json'
            expiry = time.time()+4000
            atomic(candidate, dict(access_token='new-fixture', scopes=sorted(SCOPES), expires_at_epoch=expiry))
            context = dict(task_id='fixture', endpoint='fixture')
            boundary = WorkerBoundary(base, context, lambda *args: {'fixture':True}, wait_seconds=3)
            errors = []
            def host_fixture():
                try:
                    until = time.monotonic()+2
                    while not (base/'ACCESS_REQUEST.json').exists():
                        if time.monotonic()>until: raise TimeoutError('fixture request absent')
                        time.sleep(.01)
                    (base/'STOP').touch(); time.sleep(.25)
                    common = dict(context, request_id='boundary_1', sha256=sha(candidate), expires_at_epoch=expiry)
                    atomic(base/'OFFER_boundary_1.json', dict(common, path=str(candidate), status='OFFERED'))
                    atomic(base/'CONFIRM_boundary_1.json', dict(common, status='CONFIRMED'))
                    atomic(base/'READY_boundary_1.json', common)
                except BaseException as exc: errors.append(exc)
            host = threading.Thread(target=host_fixture); host.start()
            with self.assertRaises(ab.ScopedStop):
                with ab.complete_unit(boundary): self.fail('New compute must not start')
            host.join(timeout=3); self.assertFalse(host.is_alive()); self.assertEqual(errors, [])
            self.assertEqual(sha(access), sha(candidate)); self.assertTrue((base/'STOP').exists())
            with ab.complete_unit(boundary, closeout=True): self.assertTrue(boundary.inflight)
            self.assertFalse(boundary.inflight); self.assertEqual(boundary.sequence, 1)


if __name__ == '__main__': unittest.main()
