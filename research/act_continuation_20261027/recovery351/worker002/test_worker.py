import copy
from pathlib import Path
import tarfile
import tempfile
import unittest
from ..evidence import Evidence, reference, read, ELIGIBLE
from ..adapter import RecoveryLedger
from ..test_adapter import ROOT, INHERITANCE, fixture
from .core import execute
from .supervisor import archive_terminal, terminal_view
from research.pusht_formal_eval_20261024.ledger import durable_new

REPORT = ROOT / 'reports/act_continuation_20261027/recovery351/worker002'


class CPUHooks:
    cpu_only = True

    def __init__(self, mode='stop', output=None):
        self.mode, self.output, self.calls = mode, output, []

    def before(self, unit):
        self.calls.append(('before', unit))

    def setup(self, root, output):
        self.output = output
        # Actual full inheritance must already exist before any setup/load.
        assert read(output/'PRELOAD.json')['summary']['counts']['NOT_RUN'] == 351
        self.calls.append(('setup', None))

    def load(self, name):
        self.calls.append(('load', name))
        if self.mode == 'load_error': raise RuntimeError('CPU injected load failure')
        return object()

    def qualify(self, root, contract, decision, output, models, scope):
        assert len(models) == 4
        self.calls.append(('qualification_stub', scope['qualification']['new_query_cap']))
        if self.mode == 'qualification_error': raise RuntimeError('CPU injected qualification failure')

    def evaluate(self, contract, folder, models, factory, before):
        ledger = factory(folder, contract)
        assert len(ledger.units) == 351
        assert not any((folder/'episodes').glob('*/COMMIT.json'))
        if self.mode == 'stop':
            (self.output/'STOP').write_bytes(b'CPU STOP\n')
            before(ledger.next_unit())
        elif self.mode == 'open_error':
            unit = ledger.next_unit()
            before(unit)
            self.calls.append(('new_case_stub', unit['id']))
            ledger.open(unit['id'])
            raise RuntimeError('CPU injected failure after first new OPEN')


class WorkerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        REPORT.mkdir(exist_ok=True, parents=True)
        cls.evidence = Evidence(ROOT, reference(ROOT, INHERITANCE))

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=REPORT, prefix='cpu-')
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.output = self.base/'work'
        self.scope = fixture(self.evidence)

    def run_core(self, mode):
        hooks = CPUHooks(mode)
        self.hooks = hooks
        return execute(ROOT, self.scope, self.output, hooks)

    def archive(self, publisher=None):
        scope_path = self.base/'SCOPE.json'
        durable_new(scope_path, self.scope)
        config = dict(output=self.output.relative_to(ROOT).as_posix(),
            terminal_output=(self.base/'terminal').relative_to(ROOT).as_posix(),
            scope=reference(ROOT, scope_path))
        receipt = archive_terminal(ROOT, config, self.scope, publisher)
        return receipt, self.base/'terminal/TERMINAL.tar'

    def test_preload31_then_four_load_stubs_then_stop_full384_archive(self):
        result = self.run_core('stop')
        self.assertEqual(result['status'], 'PAUSED_AT_EPISODE_BOUNDARY')
        self.assertEqual(result['summary']['counts']['UNKNOWN_OPEN_NO_REPLAY'], 2)
        self.assertEqual(len(result['inherited_measured']), 31)
        self.assertEqual(len([c for c in self.hooks.calls if c[0]=='load']), 4)
        self.assertEqual([c for c in self.hooks.calls if c[0]=='new_case_stub'], [])
        _, path = self.archive()
        with tarfile.open(path) as archive:
            self.assertIn('worker/WORKER_TERMINAL.json', archive.getnames())
            self.assertIn('worker/STOP', archive.getnames())
            self.assertIn('INHERITANCE.json', archive.getnames())

    def test_stop_before_load_does_not_even_setup(self):
        self.output.mkdir()
        (self.output/'STOP').write_bytes(b'CPU STOP\n')
        result = self.run_core('stop')
        self.assertEqual(self.hooks.calls, [])
        self.assertEqual(result['summary']['counts']['NOT_RUN'], 351)

    def test_new_unknown_stops_next_and_partial_open_archived(self):
        with self.assertRaises(RuntimeError): self.run_core('open_error')
        terminal = read(self.output/'WORKER_TERMINAL.json')
        self.assertEqual(terminal['summary']['counts']['UNKNOWN_OPEN_NO_REPLAY'], 3)
        self.assertEqual([c[1] for c in self.hooks.calls if c[0]=='new_case_stub'], [ELIGIBLE[0]])
        ledger = RecoveryLedger(self.output/'evaluation', self.evidence.value['contract'],
                                scope=self.scope, evidence=self.evidence)
        with self.assertRaises(ValueError): ledger.next_unit()
        _, path = self.archive()
        with tarfile.open(path) as archive:
            self.assertTrue(any(name.endswith('/OPEN.json') for name in archive.getnames()))
            self.assertFalse(any(name.endswith('/COMMIT.json') for name in archive.getnames()))

    def test_preexisting_new_unknown_blocks_before_any_load(self):
        ledger = RecoveryLedger(self.output/'evaluation', self.evidence.value['contract'],
                                scope=self.scope, evidence=self.evidence)
        ledger.open(ELIGIBLE[0])
        with self.assertRaises(ValueError): self.run_core('stop')
        self.assertEqual(self.hooks.calls, [])
        self.assertEqual(read(self.output/'WORKER_TERMINAL.json')['status'], 'FAILED_WITH_PRESERVED_EVIDENCE')
        self.assertEqual(read(self.output/'WORKER_TERMINAL.json')['summary']['counts']['UNKNOWN_OPEN_NO_REPLAY'],3)

    def test_load_exception_preserves_terminal_and_archive(self):
        with self.assertRaises(RuntimeError): self.run_core('load_error')
        _, path = self.archive()
        with tarfile.open(path) as archive:
            self.assertIn('worker/WORKER_TERMINAL.json', archive.getnames())
        self.assertFalse((self.output/'QUALIFICATION_BUDGET.json').exists())

    def test_qualification_exception_preserves_explicit_spend_scope(self):
        with self.assertRaises(RuntimeError): self.run_core('qualification_error')
        budget = read(self.output/'QUALIFICATION_BUDGET.json')
        self.assertEqual((budget['already_spent_queries'], budget['new_query_cap']), (12,4))
        self.assertEqual(read(self.output/'WORKER_TERMINAL.json')['summary']['counts']['NOT_RUN'],351)

    def test_cpu_cannot_use_production_hooks(self):
        hooks = CPUHooks()
        hooks.cpu_only = False
        with self.assertRaises(ValueError): execute(ROOT, self.scope, self.output, hooks)
        self.assertEqual(hooks.calls, [])

    def test_killed_before_final_still_has_full384_view(self):
        ledger = RecoveryLedger(self.output/'evaluation', self.evidence.value['contract'],
                                scope=self.scope, evidence=self.evidence)
        ledger.open(ELIGIBLE[0])
        self.assertFalse((self.output/'WORKER_TERMINAL.json').exists())
        view = terminal_view(ROOT, self.scope, self.output)
        self.assertEqual(len(view['rows']),384)
        self.assertEqual(view['counts']['UNKNOWN_OPEN_NO_REPLAY'],3)
        self.assertEqual(len(view['inherited_measured']),31)


if __name__ == '__main__':
    unittest.main()
