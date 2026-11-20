"""CPU Store-shaped fixtures only; these are NOT provider qualification evidence."""
from contextlib import contextmanager
from pathlib import Path
import tarfile
import tempfile
import time
import unittest

from .publisher import Publisher, TIER, LINE, PARENT
from .hooks import ProviderBlockHooks
from ..job_prepare004.entry_block import immutable, read, sha, local_record
from ..native_matrix001.evaluation_job import verify_full_diagnostic, verify_reservation
from ..native_matrix001.diagnostic_evidence import verify_persistence


class Response:
    def __init__(self, page): self.page = page
    def json(self): return self.page
    def close(self): pass


class FixtureAPI:
    def __init__(self):
        self.objects, self.page, self.readbacks = {}, {'files': []}, []
        self.corrupt, self.wrong_count = False, False
        self.queries = []

    def request(self, method, url, **kwargs):
        if method != 'GET': raise AssertionError('Fixture never performs network writes')
        self.queries.append(kwargs)
        return Response(self.page)

    def verify_bytes(self, file_id, digest, maximum, output=None):
        raw = self.objects[file_id]
        if self.corrupt: raw = b'X' + raw[1:]
        self.readbacks.append(file_id)
        if output:
            for offset in range(0, len(raw), 7): output.write(raw[offset:offset + 7])
        return len(raw) - int(self.wrong_count)


class FixtureStore:
    """Memory remote with the qualified Store call shape; no cloud claims."""
    def __init__(self, private):
        self.private, self.api, self.calls = private, FixtureAPI(), []
        self.fail, self.spoof, self.mutate = False, False, False
        private.mkdir()
        immutable(private / 'namespaces.json', {LINE: dict(id=PARENT, status='READY')})

    def put(self, source, line, generation, digest, cap):
        raw = Path(source).read_bytes()
        self.calls.append((line, generation, digest, cap))
        if self.fail: raise RuntimeError('Fixture uncertain PUT acknowledgement')
        file_id = 'FIXTURE_ONLY_' + str(len(self.calls))
        self.api.objects[file_id] = raw
        if self.mutate: Path(source).write_bytes(raw + b'changed')
        if self.spoof: return local_record(source, label='spoof')
        return dict(file_id=file_id, parent_id=PARENT, line=line, generation=generation,
                    bytes=len(raw), sha256=digest, tier=TIER)


class TestProvider(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='.fixture-', dir=Path(__file__).parent)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.store = FixtureStore(self.root / 'private')
        self.contexts = []
        self.deadline = time.time() + 10000
        self.job = dict(job_id='a' * 64, budget=dict(max_job_seconds=10000, closeout_seconds=300))
        self.pub = self.publisher()
        self.base = self.root / 'job'
        self.base.mkdir()
        self.staging = dict(deployment=str(self.root / 'deployment'), max_small_archive_bytes=1048576,
                            max_result_archive_bytes=2097152, min_free_bytes=1)
        self.hooks = ProviderBlockHooks(self.job, {}, self.staging, self.base,
                   started_epoch=self.deadline - 10000, publisher=self.pub, supervise=lambda *a, **k: 0)

    @contextmanager
    def operation(self, *, closeout=False):
        self.contexts.append(closeout)
        yield

    def publisher(self):
        return Publisher(self.store, 'a' * 64, self.root / 'journal', self.deadline, self.operation)

    def source(self, name='source', raw=b'fixture payload'):
        path = self.root / name
        path.write_bytes(raw)
        return path

    def test_put_and_independent_streamed_readback(self):
        path = self.source()
        proof = self.pub.publish(path, 'reserved', 100)
        self.assertTrue(proof['provider_persisted'])
        self.assertEqual(proof['sha256'], sha(path))
        self.assertEqual(len(self.store.calls), 1)
        self.assertEqual(len(self.store.api.readbacks), 1)
        self.assertEqual(self.contexts, [False])
        self.publisher()  # verified journals permit a distinct successor

    def test_same_generation_never_put_twice(self):
        path = self.source()
        self.pub.publish(path, 'reserved', 100)
        with self.assertRaises(FileExistsError): self.pub.publish(path, 'reserved', 100)
        self.assertEqual(len(self.store.calls), 1)

    def test_uncertain_put_blocks_restart_and_successors(self):
        self.store.fail = True
        with self.assertRaisesRegex(RuntimeError, 'uncertain'): self.pub.publish(self.source(), 'reserved', 100)
        self.store.fail = False
        with self.assertRaisesRegex(RuntimeError, 'UNCERTAIN'): self.publisher()
        with self.assertRaisesRegex(RuntimeError, 'UNCERTAIN'): self.pub.publish(self.source('next'), 'closeout', 100)
        self.assertEqual(len(self.store.calls), 1)

    def test_store_journal_unknown_blocks_automatic_resume(self):
        uploads = self.store.private / 'uploads'
        uploads.mkdir()
        immutable(uploads / ('b1-' + self.pub.prefix + '_lost.json'), dict(status='CHUNK_IN_FLIGHT'))
        with self.assertRaisesRegex(RuntimeError, 'Store journal'): self.publisher()
        self.assertEqual(self.store.calls, [])

    def test_local_receipt_tier_spoof_rejected(self):
        self.store.spoof = True
        with self.assertRaisesRegex(ValueError, 'local receipt'): self.pub.publish(self.source(), 'spoof', 100)
        self.assertFalse(list(self.pub.directory.glob('*.VERIFIED.json')))

    def test_corrupt_provider_bytes_rejected_even_with_correct_receipt(self):
        self.store.api.corrupt = True
        with self.assertRaisesRegex(ValueError, 'readback'): self.pub.publish(self.source(), 'corrupt', 100)

    def test_provider_count_must_match(self):
        self.store.api.wrong_count = True
        with self.assertRaisesRegex(ValueError, 'readback'): self.pub.publish(self.source(), 'count', 100)

    def test_source_change_during_put_is_terminal(self):
        self.store.mutate = True
        with self.assertRaisesRegex(ValueError, 'stable source'): self.pub.publish(self.source(), 'changed', 100)
        with self.assertRaises(RuntimeError): self.publisher()

    def test_complete_remote_search_refuses_existing_and_incomplete(self):
        for page in ({'files': [{'id': 'old'}]}, {'files': [], 'nextPageToken': 'more'},
                     {'files': [], 'incompleteSearch': True}, {}):
            self.store.api.page = page
            with self.assertRaises((ValueError, RuntimeError)): self.pub.assert_new_job()
        self.assertEqual(self.store.calls, [])

    def test_prebound_namespace_required(self):
        (self.store.private / 'namespaces.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'namespace mapping'): self.publisher()

    def test_expired_deadline_and_source_cap_refuse_before_put(self):
        self.pub.deadline = time.time() - 1
        with self.assertRaises(TimeoutError): self.pub.publish(self.source(), 'expired', 100)
        self.pub.deadline = self.deadline
        with self.assertRaises(ValueError): self.pub.publish(self.source('large'), 'large', 1)
        self.assertEqual(self.store.calls, [])

    def test_tampered_terminal_does_not_unlock_successor(self):
        self.pub.publish(self.source(), 'reserved', 100)
        terminal = next(self.pub.directory.glob('*.VERIFIED.json'))
        terminal.write_text('{}')
        with self.assertRaisesRegex(ValueError, 'terminal differs'): self.publisher()

    def test_stop_before_job_reservation_never_puts(self):
        (self.base / 'STOP').touch()
        with self.assertRaisesRegex(RuntimeError, 'no STOP'):
            self.hooks.reserve_job(self.base / 'absent', self.job)
        self.assertEqual(self.store.calls, [])

    def test_reserve_job_publishes_scope_and_exact_opening_marker(self):
        for name in ('JOB.json', 'REGISTRATION.json', 'STAGING.json'): immutable(self.base / name, {})
        started = self.base / 'JOB_STARTED.json'
        immutable(started, dict(deadline_epoch=self.deadline))
        self.hooks.reserve_job(started, self.job)
        verify_reservation(self.base)
        self.assertEqual(len(self.store.calls), 2)
        self.assertTrue(read(self.base / 'JOB_SCOPE_PROVIDER.json')['provider_persisted'])
        self.assertFalse((self.base / 'JOB_LOCAL_RECEIPT.json').exists())

    def diagnostic(self):
        base = self.base / 'diagnostics' / 'dose120_seed886101'
        out = base / 'model_offline16'
        out.mkdir(parents=True)
        for name in ['OPENED.json', 'RESULT.json'] + [f'FRAME_{i:02d}_{kind}.json' for i in range(16) for kind in ('STARTED', 'RESULT')]:
            immutable(out / name, dict(fixture_only=True, record=name))
        terminal = base / 'DIAGNOSTIC_FINISHED.json'
        immutable(terminal, dict(exit_code=0))
        return base, terminal

    def test_all_34_diagnostic_records_pass_existing_archive_verifiers(self):
        base, terminal = self.diagnostic()
        ref = self.hooks.persist_diagnostic(base, terminal)
        verify_full_diagnostic(base, ref)
        verify_persistence(base, base / 'model_offline16', ref)
        self.assertTrue(ref['provider_persisted'])
        self.assertTrue(self.contexts[-1])

    def native(self):
        key = 'dose120_seed886101_root941002'
        base = self.base / 'cases' / key
        base.mkdir(parents=True)
        scope = dict(root=941002, model_id='dose120_seed886101', model_sha256='b' * 64,
                     technical_native_seconds_cap=200, audit_seconds=25, pack_seconds=25)
        immutable(base / 'NATIVE_CONTRACT.json', scope)
        started = self.base / 'STARTED.json'
        immutable(started, dict(case_id=key))
        self.hooks.cells[key] = dict(clock_start=self.hooks.clock())
        native = self.hooks.native_hooks(dict(contract_id='c' * 64), 1000)
        return native, base, started

    def test_native_dispatch_emits_worker_required_provider_file(self):
        native, base, started = self.native()
        native.reserve(started, base)
        proof = read(base / 'STUDENT_DISPATCH_PROVIDER.json')
        marker = base / 'STUDENT_DISPATCH.json'
        self.assertEqual((proof['sha256'], proof['bytes']), (sha(marker), marker.stat().st_size))
        self.assertEqual(read(marker)['state'], 'RESERVED_NOT_OPENED')
        self.assertTrue(proof['file_id'])
        self.assertFalse((base / 'STUDENT_DISPATCH_LOCAL_RECEIPT.json').exists())

    def test_native_dispatch_uncertainty_never_writes_provider_marker(self):
        native, base, started = self.native()
        self.store.fail = True
        with self.assertRaises(RuntimeError): native.reserve(started, base)
        self.assertTrue((base / 'STUDENT_DISPATCH.json').exists())
        self.assertFalse((base / 'STUDENT_DISPATCH_PROVIDER.json').exists())

    def test_expired_cell_wall_preserves_archive_without_completion_receipt(self):
        native, base, started = self.native()
        self.hooks.cells[base.name]['clock_start'] -= 851
        with self.assertRaises(TimeoutError): native.reserve(started, base)
        self.assertEqual(self.store.calls, [])
        finished = self.base / 'FINISHED.json'
        immutable(finished, dict(status='TECHNICAL_UNKNOWN'))
        with self.assertRaisesRegex(TimeoutError, 'archived'): native.persist(base, finished)
        self.assertTrue((base / 'native_delivery/PROVIDER.json').exists())
        self.assertFalse((base / 'NATIVE_PROVIDER_RECEIPT.json').exists())

    def test_failed_diagnostic_archive_retained_without_success_reference(self):
        base = self.base / 'diagnostics' / 'failed'
        base.mkdir(parents=True)
        terminal = base / 'DIAGNOSTIC_FINISHED.json'
        immutable(terminal, dict(exit_code=2))
        self.assertIsNone(self.hooks.persist_diagnostic(base, terminal))
        self.assertTrue((base / 'delivery/PROVIDER.json').exists())

    def test_native_and_job_closeout_publish_actual_archives_without_private(self):
        native, base, started = self.native()
        native.reserve(started, base)
        finished = self.base / 'FINISHED.json'
        immutable(finished, dict(status='TECHNICAL_UNKNOWN'))
        (base / 'native').mkdir()
        immutable(base / 'native/WORKER_RESULT.json', dict(fixture_only=True))
        native.persist(base, finished)
        self.assertTrue((base / 'NATIVE_PROVIDER_RECEIPT.json').exists())
        secret = base / 'deployment/private'
        secret.mkdir(parents=True)
        immutable(secret / 'access.json', dict(token='FIXTURE_SECRET_DO_NOT_ARCHIVE'))
        end = self.base / 'JOB_FINISHED.json'
        immutable(end, dict(status='failed_fixture'))
        self.hooks.persist_job(self.base, end)
        self.assertTrue((self.base / 'JOB_CLOSEOUT_PROVIDER.json').exists())
        with tarfile.open(self.base / 'closeout/FULL_RESULT.tar') as stream:
            names = stream.getnames()
            self.assertIn('JOB_FINISHED.json', names)
            self.assertIn('cases/' + base.name + '/native_delivery/FULL_RESULT.tar', names)
            self.assertFalse(any('access.json' in name or 'deployment' in name for name in names))

    def test_unresolved_child_refuses_snapshot_and_provider_write(self):
        base, terminal = self.diagnostic()
        (base / 'supervised').mkdir()
        immutable(base / 'supervised/UNRESOLVED_CHILD.json', {})
        with self.assertRaisesRegex(RuntimeError, 'closure unresolved'): self.hooks.persist_diagnostic(base, terminal)
        self.assertEqual(self.store.calls, [])


if __name__ == '__main__':
    unittest.main(verbosity=2)
