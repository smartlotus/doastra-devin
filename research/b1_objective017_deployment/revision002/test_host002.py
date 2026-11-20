"""Attempt 002 host transaction: replay guard, scoped STOP, one no-retry send.

All journal writes land in isolated temporary directories; the real attempt 001
journal and the real revision002 lifecycle directory are never created here.
"""
import copy
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

from research.b1_objective017_deployment import request as request001
from research.b1_objective017_deployment.notebook import build
from research.b1_objective017_deployment.overlay import BASE
from research.b1_objective017_deployment.revision002 import host002, notebook002, request002
from research.pusht_formal_act_20261024.portable_unit.manifest import sha, digest

# The exact bytes attempt 001 submitted, recorded in its own HOST_BINDING.json.
ROOT = Path(__file__).resolve().parents[3]
PAIR001_NOTEBOOK_SHA = 'b48bf29d54cb878093c1ac99e10b8e25645439f1813a7c86cd243d75bf70cf07'
PAIR001_DERIVED_REF = 'lotus30/doastra-b1-objective017-uniform-vs-dx4-pair001'


class Host002Tests(unittest.TestCase):
    def setUp(self):
        self.assertTrue(notebook002.READBACK.is_file(), 'local readback receipt required')
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.addCleanup(patch.stopall)
        self.lifecycle = self.root/'revision002'/'objective017-pair002'
        patch.object(host002, 'LIFECYCLE', self.lifecycle).start()
        self.pair001 = self.make_pair001_journal(self.root/'host091'/'objective017-pair001')
        patch.object(host002, 'PAIR001_JOURNAL', self.pair001).start()
        self.notebook = self.root/'objective017_pair002.ipynb'
        build(BASE/'packet001', self.notebook)
        self.fields = request002.prepare(self.notebook, notebook002.READBACK)
        self.raw = dict(kernelId=8, versionNumber=1, ref='/code/'+request002.KERNEL)
        self.send = Mock(return_value=self.raw)

    def make_pair001_journal(self, folder, *, notebook_sha256=PAIR001_NOTEBOOK_SHA,
                             kernel_ref=None, saved_ref=PAIR001_DERIVED_REF):
        """Lay down a journal shaped exactly like the closed attempt 001."""
        folder.mkdir(parents=True, exist_ok=True)
        binding = dict(candidate_id=host002.CANDIDATE,
                       kernel_ref=kernel_ref or request002.FROZEN_KERNEL_001,
                       lifecycle=str(folder), notebook_sha256=notebook_sha256,
                       request_sha256='0'*64, readback_sha256='0'*64,
                       timing=host002.TIMING, automatic_replay=False)
        (folder/'HOST_BINDING.json').write_text(json.dumps(binding), encoding='utf-8')
        (folder/'SAVE_RESPONSE.json').write_text(json.dumps(
            dict(kernelId=141511588, versionNumber=1, ref='/code/'+saved_ref)), encoding='utf-8')
        return folder

    def submit(self):
        with patch.object(request002, 'prepare', return_value=self.fields):
            return host002.submit(self.notebook, notebook002.READBACK, self.send,
                                  clock=lambda: 1000)

    def evidence(self):
        self.submit()
        self.out = self.root/'output'
        self.out.mkdir()
        def save(name, value):
            target = self.root/name
            target.write_text(json.dumps(value), encoding='utf-8')
            return target
        source = {'metadata': {'id': 8, 'currentVersionNumber': 1, 'ref': request002.KERNEL},
                  'blob': {'source': self.notebook.read_text(encoding='utf-8')}}
        snapshot = dict(before=source, after=source, status={'status': 'COMPLETE'})
        before = save('BEFORE.json', snapshot)
        after = save('AFTER.json', snapshot)
        source_path = save('SOURCE.json', source)
        terminal = save('TERMINAL.json', dict(kernel_id=8, version=1, ref=request002.KERNEL,
                                              provider={'status': 'COMPLETE'}))
        body = save('LOG_BODY.json', [{'stream_name': 'stdout', 'time': 1, 'data': 'fixture'}])
        log = save('LOG_TRANSPORT.json', dict(request_method='GET',
            request_path='/v1/kernels/logs/stream/'+request002.KERNEL, version_label='v1',
            http_status=200, content_type='application/json', response_bytes=body.stat().st_size,
            response_sha256=sha(body), observed_utc='2026-10-29T13:40:00+00:00'))
        save('output/PROVIDER_CLOCK.json', dict(candidate_id=host002.CANDIDATE,
             automatic_replay=False,
             **{k: v for k, v in host002.TIMING.items() if k != 'operation_seconds'}))
        (self.out/'RESULTS.tar').write_bytes(b'archive bytes are a fixture, not scientific evidence')
        save('output/ARCHIVE.json', dict(sha256=sha(self.out/'RESULTS.tar'),
                                         bytes=(self.out/'RESULTS.tar').stat().st_size))
        self.acceptance = dict(status='PAIRED_FIT_AUDITED_HOST_CLOSURE_AND_RELEASE_NOT_CERTIFIED',
                               provider_identity_verified=True, kernel_id=8, version=1)
        self.audit = Mock(return_value=self.acceptance)
        self.args = dict(notebook=self.notebook, output=self.out, schedule=self.root/'schedule',
            dataset=self.root/'dataset', contract_path=self.root/'contract', before=before,
            after=after, log_receipt=log, log_body=body, terminal_path=terminal,
            source_path=source_path, audit=self.audit)

    # --- the attempt 001 replay guard ----------------------------------------
    def test_real_attempt_001_journal_admits_a_repair_not_a_replay(self):
        patch.stopall()
        patch.object(host002, 'PAIR001_JOURNAL', request002.PAIR001_JOURNAL).start()
        self.addCleanup(patch.stopall)
        receipt = json.loads((notebook002.OUTPUT_DIR/notebook002.RECEIPT_NAME).read_bytes())
        self.assertEqual(receipt['built']['sha256'], sha(self.notebook),
                         'the fixed generator must still emit the published notebook byte-for-byte')
        self.assertNotEqual(sha(self.notebook), PAIR001_NOTEBOOK_SHA)
        self.assertIsNone(host002.pair001_replay_condition())
        self.assertIsNone(host002.pair001_replay_condition(sha(self.notebook)))
        host002.ensure_not_replaying(sha(self.notebook))

    def test_refuses_the_notebook_bytes_attempt_001_already_consumed(self):
        with self.assertRaisesRegex(ValueError, 'replay, not a repair'):
            host002.ensure_not_replaying(PAIR001_NOTEBOOK_SHA)
        self.assertFalse(self.lifecycle.exists())
        self.send.assert_not_called()

    def test_refuses_a_title_whose_derived_slug_lands_on_the_consumed_kernel(self):
        with patch.object(request002, 'KERNEL', PAIR001_DERIVED_REF):
            with self.assertRaisesRegex(ValueError, 'version 2 of a closed attempt'):
                host002.ensure_not_replaying()
            with self.assertRaisesRegex(ValueError, 'version 2 of a closed attempt'):
                host002.submit(self.notebook, notebook002.READBACK, self.send)
        self.assertFalse(self.lifecycle.exists())
        self.send.assert_not_called()

    def test_refuses_when_attempt_001_already_committed_an_accepted_task(self):
        (self.pair001/'TASK_COMMITTED.json').write_text('{}', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'double-run a closed transaction'):
            host002.ensure_not_replaying()

    def test_refuses_when_attempt_001_carries_its_own_scoped_stop(self):
        (self.pair001.parent/'STOP').write_text(json.dumps(
            dict(candidate_id=host002.CANDIDATE,
                 status='STOP_NO_SUCCESSOR_CURRENT_BATCH_CANCEL_NOT_CONFIRMED')), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'may not treat that as a successor'):
            host002.ensure_not_replaying()

    def test_refuses_when_attempt_001_journal_is_absent_or_rewritten(self):
        patch.stopall()
        patch.object(host002, 'PAIR001_JOURNAL', self.root/'nowhere').start()
        self.addCleanup(patch.stopall)
        with self.assertRaisesRegex(ValueError, 'Attempt 001 journal is absent'):
            host002.ensure_not_replaying()
        self.make_pair001_journal(self.root/'other', kernel_ref='lotus30/rewritten-pair001')
        patch.object(host002, 'PAIR001_JOURNAL', self.root/'other').start()
        with self.assertRaisesRegex(ValueError, 'no longer equals the frozen constant'):
            host002.ensure_not_replaying()

    def test_submit_refuses_replay_before_any_journal_or_send(self):
        self.make_pair001_journal(self.root/'replay', notebook_sha256=sha(self.notebook))
        patch.object(host002, 'PAIR001_JOURNAL', self.root/'replay').start()
        with self.assertRaisesRegex(ValueError, 'replay'):
            host002.submit(self.notebook, notebook002.READBACK, self.send)
        self.assertFalse(self.lifecycle.exists())
        self.send.assert_not_called()

    # --- the fixed single transaction ----------------------------------------
    def test_submit_reconciles_the_title_derived_provider_ref(self):
        state = self.submit()
        self.assertEqual(state['status'], 'SUBMITTED_UNVERIFIED')
        self.assertEqual(state['provider_calls'], 1)
        self.assertEqual(state['kernel_ref'], request002.KERNEL)
        self.assertEqual(host002.read(self.lifecycle/'SUBMISSION.json'),
                         dict(kernel_id=8, version=1, ref=request002.KERNEL))
        self.assertIn('derived_slug_basis', host002.read(self.lifecycle/'HOST_BINDING.json'))
        self.send.assert_called_once()

    def test_reconcile_rejects_the_attempt_001_shaped_response(self):
        self.send.return_value = dict(kernelId=141511588, versionNumber=1,
                                      ref='/code/'+PAIR001_DERIVED_REF)
        with self.assertRaisesRegex(ValueError, 'Exact first-version target response required'):
            self.submit()
        self.assertEqual(host002.read(self.lifecycle/'SAVE_RESPONSE.json'), self.send.return_value)
        self.send.assert_called_once()

    def test_duplicate_transaction_never_sends_twice(self):
        self.submit()
        with self.assertRaisesRegex(ValueError, 'reconcile only'):
            self.submit()
        import inspect
        self.assertNotIn('lifecycle', inspect.signature(host002.submit).parameters)
        self.assertNotIn('destination', inspect.signature(host002.submit).parameters)
        self.send.assert_called_once()

    def test_unknown_send_and_interruption_never_retry(self):
        self.send.side_effect = TimeoutError('unknown provider result')
        with self.assertRaises(TimeoutError):
            self.submit()
        with self.assertRaises(ValueError):
            self.submit()
        self.assertEqual(host002.read(self.lifecycle/'SAVE_ERROR.json')['status'],
                         'UNKNOWN_RECONCILE_NO_RETRY')
        self.send.assert_called_once()

    def test_stop_before_reservation_blocks_without_writing_a_journal(self):
        host002.request_stop()
        with self.assertRaises(InterruptedError):
            self.submit()
        self.send.assert_not_called()
        self.assertFalse(self.lifecycle.exists())

    def test_stop_is_scoped_to_pair002_and_leaves_attempt_001_untouched(self):
        host002.request_stop()
        self.assertEqual(host002.stop_paths()[0], self.root/'revision002'/'STOP')
        self.assertTrue(host002.stop_paths()[0].exists())
        self.assertFalse((BASE/'host091'/'STOP').exists())
        self.assertFalse((BASE/'STOP').exists())
        self.assertFalse((BASE/'host091'/'objective017-pair001').parent/'STOP'
                         == host002.stop_paths()[0],
                         'attempt 002 must not share attempt 001 scoped STOP path')

    def test_stop_while_send_blocked_never_resends(self):
        entered, release, errors = threading.Event(), threading.Event(), []
        def blocked(fields):
            entered.set()
            if not release.wait(5):
                raise AssertionError('test send was not released')
            raise TimeoutError('uncertain response after STOP')
        self.send.side_effect = blocked
        def launch():
            try:
                self.submit()
            except BaseException as error:
                errors.append(error)
        thread = threading.Thread(target=launch)
        thread.start()
        try:
            self.assertTrue(entered.wait(5))
            host002.request_stop()
            self.assertTrue(host002.stop_paths()[0].exists())
            self.assertTrue((self.lifecycle/'SAVE_ATTEMPT.json').exists())
        finally:
            release.set()
            thread.join(5)
        self.assertFalse(thread.is_alive())
        self.assertIsInstance(errors[0], TimeoutError)
        with self.assertRaises(InterruptedError):
            self.submit()
        self.send.assert_called_once()

    # --- closure -------------------------------------------------------------
    def test_full_accepted_pair002_task_closes_once(self):
        self.evidence()
        result = host002.close(**self.args)
        self.assertEqual(result, host002.close(**self.args))
        self.assertEqual(result['attempt'], '002')
        self.assertEqual(result['kernel_ref'], request002.KERNEL)
        self.assertEqual(result['account_resource_release'], 'UNKNOWN')
        self.assertTrue(result['task_session_terminated'])
        self.assertEqual(host002.journal.read_state(self.lifecycle)['status'],
                         'COLLECTED_READY_FOR_ACCEPTANCE')
        self.send.assert_called_once()

    def test_terminal_but_invalid_output_does_not_close(self):
        self.evidence()
        self.audit.side_effect = ValueError('missing prediction or bad restoration')
        with self.assertRaises(ValueError):
            host002.close(**self.args)
        self.assertFalse((self.lifecycle/'TASK_COMMITTED.json').exists())

    def test_changed_exact_version_or_budget_is_rejected(self):
        self.evidence()
        original = host002.read(self.args['after'])
        changed = copy.deepcopy(original)
        changed['after']['metadata']['currentVersionNumber'] = 2
        self.args['after'].write_text(json.dumps(changed), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Exact source/version mismatch'):
            host002.close(**self.args)
        self.args['after'].write_text(json.dumps(original), encoding='utf-8')
        clock_path = self.out/'PROVIDER_CLOCK.json'
        clock = host002.read(clock_path)
        clock['setup_seconds'] = 901
        clock_path.write_text(json.dumps(clock), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'provider budget differs'):
            host002.close(**self.args)
        self.assertFalse((self.lifecycle/'TASK_COMMITTED.json').exists())

    def test_attempt_001_module_identity_is_untouched_by_host002(self):
        self.submit()
        self.assertEqual(request001.KERNEL, 'lotus30/doastra-b1-objective017-pair001')
        self.assertEqual(host002.request001, request001)
        self.assertFalse((BASE/'host091'/'objective017-pair001'/'revision002').exists())
        binding = json.loads((request002.PAIR001_JOURNAL/'HOST_BINDING.json').read_bytes())
        self.assertEqual(binding['kernel_ref'], request001.KERNEL)
        self.assertEqual(binding['notebook_sha256'], PAIR001_NOTEBOOK_SHA)

    def test_digest_of_timing_snapshot_matches_the_frozen_attempt_001_budget(self):
        self.assertEqual(digest(host002.TIMING),
                         'dd03b9cf2b24136de8f7961fc963bfa8bfa2583f8a45fb78937fe41f9622e0e7')

    def test_candidate_and_budget_are_the_unchanged_frozen_contract(self):
        from research.b1_objective_pair_20261028.entry import load_contract
        contract = load_contract(ROOT/'reports/project_status_20261028/b1_objective017/CONTRACT_CANDIDATE.json')
        self.assertEqual(contract['candidate_id'], host002.CANDIDATE)
        self.assertEqual(contract['arms'], ['uniform', 'dx4'])
        budget = contract['budget']
        self.assertEqual((budget['provider_total_seconds'], budget['setup_seconds'],
                          budget['whole_child_scientific_window_seconds'],
                          budget['closeout_reserve_seconds'],
                          budget['original_operation_guard_seconds']), (2400, 900, 600, 900, 300))
        self.assertEqual(host002.TIMING, dict(total_seconds=2400, setup_seconds=900,
                                             child_seconds=600, closeout_seconds=900,
                                             operation_seconds=300))


if __name__ == '__main__':
    unittest.main()
