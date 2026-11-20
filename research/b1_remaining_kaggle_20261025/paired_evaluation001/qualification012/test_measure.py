"""CPU fixtures only: no provider, model, environment setup or science."""
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import tempfile
import time
import unittest
from unittest.mock import patch

from . import measure as m
from ..job_prepare004.entry_block import immutable, read, sha
from ..phased011.test_phases import MemoryStore
from ..phased011.runner import PhaseHooks
from ..provider_persistence010.publisher import Publisher


class Hooks(PhaseHooks):
    def preflight(self):
        self.preflight_observed = True

    def run(self, command, base, bound):
        if command[1:] != ['-B', '-c', 'pass'] or bound != 60:
            raise AssertionError('Qualification must never dispatch science')
        folder = Path(base) / 'supervised'
        folder.mkdir()
        owner = dict(pid=123, boot_id='CPU_FIXTURE', start_ticks=1)
        immutable(folder / 'OWNER.json', dict(owner, process_group=123))
        immutable(folder / 'EXIT.json', dict(child=owner, process_group_empty=True,
                    owned_descendants_empty=True, stdout_closed=True, exit_code=0))
        return 0


class QualificationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='.fixture-', dir=Path(__file__).parent)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.config = m.seal(dict(attempt='CPU_FIXTURE_ONLY', payload_bytes=65536,
            phase_code_root=str(self.root / 'source'), freeze={}))
        self.store = MemoryStore(self.root / 'private')
        self.operations = []
        self.prepared_calls = 0

    @contextmanager
    def operation(self, *, closeout=False):
        self.operations.append(closeout)
        yield

    def prepare(self, config, directory, began, deadline):
        self.prepared_calls += 1
        pub = Publisher(self.store, config['qualification_id'], directory / 'provider_journal',
                        deadline, self.operation)
        stage = dict(deployment=str(self.root / 'deployment'), phase_code_root=str(self.root / 'source'),
            max_small_archive_bytes=1048576, max_result_archive_bytes=2097152,
            min_free_bytes=1, termination_grace_seconds=30)
        job = dict(job_id=config['qualification_id'], budget=dict(max_job_seconds=2400, closeout_seconds=900))
        for name, value in [('STAGING.json', stage), ('JOB.json', job), ('REGISTRATION.json', {})]:
            immutable(directory / name, value)
        hooks = Hooks(job, {}, stage, directory, started_epoch=began, publisher=pub)
        boundary = SimpleNamespace(controlled=SimpleNamespace(base=self.root / 'exchange'))
        return hooks, boundary

    def execute(self, **kwargs):
        return m.execute(self.config, self.root / 'run', fixture=True,
                         preparation=self.prepare, **kwargs)

    def test_original_interfaces_complete_but_never_admit(self):
        result = self.execute()
        self.assertEqual(result['status'], 'FIXTURE_ONLY')
        self.assertFalse(result['scientific_admission'])
        self.assertEqual(result['diagnostic_allowance_consumed'], 0)
        self.assertEqual(len(self.store.calls), 5)  # scope,reserve,claim,artifact,closeout
        self.assertEqual(len(self.store.api.readbacks), 6)  # every PUT plus consumer
        self.assertEqual([r['name'] for r in result['measurements']],
            ['setup', 'admission', 'scope_reservation', 'claim', 'supervised_closure',
             'payload_creation', 'pack_put_readback', 'consumer', 'exchange_closed', 'closeout'])
        observed = read(self.root / 'run/JOB_FINISHED.json')
        self.assertEqual(observed['measured_payload_bytes'], 65536)
        self.assertGreater(observed['measured_archive_bytes'], 65536)
        self.assertIn('actual diagnostic output shape/size', observed['unmeasured'])

    def test_same_run_is_not_replayed(self):
        self.execute()
        with self.assertRaises(FileExistsError):
            self.execute()
        self.assertEqual(self.prepared_calls, 1)

    def test_cold_duplicate_scientific_free_qualification_refused(self):
        self.execute()
        other = m.execute(self.config, self.root / 'different_vm', fixture=True, preparation=self.prepare)
        self.assertEqual(other['status'], 'UNKNOWN_OR_FAILED_NO_REPLAY')
        self.assertEqual(other['error']['type'], 'RuntimeError')
        self.assertFalse(any('offline_' in c[1] or 'native_' in c[1] for c in self.store.calls))

    def test_uncertain_put_is_preserved_not_retried(self):
        self.store.fail = True
        result = self.execute()
        self.assertEqual(result['status'], 'UNKNOWN_OR_FAILED_NO_REPLAY')
        self.assertEqual(len(self.store.calls), 1)
        self.assertEqual(result['closeout_error']['type'], 'RuntimeError')
        self.assertEqual(len(list((self.root / 'run/provider_journal').glob('*.INTENT.json'))), 1)
        self.assertFalse(list((self.root / 'run/provider_journal').glob('*.VERIFIED.json')))

    def test_corrupt_readback_stops_before_child(self):
        self.store.api.corrupt = True
        result = self.execute()
        self.assertEqual(result['error']['type'], 'ValueError')
        self.assertFalse((self.root / 'run/qualification_child').exists())

    def test_setup_failure_leaves_no_provider_or_claim(self):
        def fail(*args):
            raise TimeoutError('CPU fixture setup deadline')
        result = m.execute(self.config, self.root / 'run', fixture=True, preparation=fail)
        self.assertEqual(result['error']['type'], 'TimeoutError')
        self.assertEqual(result['closeout_error']['type'], 'NO_ORIGINAL_BOUNDARY_OR_HOOKS')
        self.assertEqual(self.store.calls, [])

    def test_consumer_reserve_keeps_original900_closeout(self):
        with patch.object(m.time, 'time', wraps=time.time):
            # Keep actual original011 guard: consumer late in compute is refused.
            target = self.root / 'artifact'
            target.write_bytes(b'opaque')
            proof = dict(generation='x')
            pub = Publisher(self.store, 'a' * 64, self.root / 'pub', time.time() + 1199, self.operation)
            proof = pub.publish(target, 'opaque', 1024)
            with self.assertRaisesRegex(TimeoutError, '900 closeout'):
                m.evidence.readback(target, proof, pub, generation=proof['generation'],
                    pipeline=dict(fixture_only=True), allow_fixture=True)

    def test_production_rejects_injected_fixture_adapter(self):
        with self.assertRaisesRegex(ValueError, 'original prepared-VM'):
            m.execute(self.config, self.root / 'run', preparation=self.prepare)
        self.assertFalse((self.root / 'run').exists())

    def test_source_drift_and_expanded_budget_rejected_before_setup(self):
        for key, value in [('sources', {}), ('max_seconds', 2401), ('closeout_seconds', 899),
                           ('scientific_admission', True)]:
            altered = deepcopy(self.config)
            altered[key] = value
            altered['qualification_id'] = m.block_job.digest({k: v for k, v in altered.items()
                                                              if k != 'qualification_id'})
            with self.assertRaises(ValueError):
                m.execute(altered, self.root / 'run', fixture=True, preparation=self.prepare)
        self.assertEqual(self.prepared_calls, 0)

    def test_original_entry_clock_cannot_be_reset_after_setup(self):
        with self.assertRaises(ValueError):
            self.execute(started_epoch=time.time() - 1501)
        self.assertEqual(self.prepared_calls, 0)

    def test_cli_main_module_keeps_qualified_source_names(self):
        expected = m.sources()
        with patch.object(m, '__name__', '__main__'):
            self.assertEqual(m.sources(), expected)

    def test_stop_before_admission_opens_no_provider_object(self):
        def preparation(*args):
            hooks, boundary = self.prepare(*args)
            (hooks.directory / 'STOP').touch()
            return hooks, boundary
        result = m.execute(self.config, self.root / 'run', fixture=True, preparation=preparation)
        self.assertEqual(result['error']['type'], 'RuntimeError')
        # Only finite closeout is allowed after STOP; no scope/claim/child/payload.
        self.assertEqual(len(self.store.calls), 1)
        self.assertTrue(self.store.calls[0][1].endswith('_job_closeout'))
        self.assertFalse((self.root / 'run/qualification_child').exists())


if __name__ == '__main__':
    unittest.main()
