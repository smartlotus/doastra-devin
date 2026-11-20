"""Host wiring fixtures only; all writes use isolated temporary directories."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from . import host
from research.pusht_formal_act_20261024.portable_unit.manifest import sha, digest


class HostTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.lifecycle = self.root/'canonical-pair001'
        self.addCleanup(patch.stopall)
        patch.object(host, 'LIFECYCLE', self.lifecycle).start()
        self.notebook = self.root/'notebook.json'
        self.nb = {'cells': [{'cell_type': 'code', 'source': 'fixture = 1'}]}
        self.notebook.write_text(json.dumps(self.nb))
        self.readback = self.root/'READBACK.json'
        self.readback.write_text('{}')
        self.fields = dict(slug=host.request.KERNEL, session_timeout_seconds=2400)
        self.raw = dict(kernelId=7, versionNumber=1, ref='/code/'+host.request.KERNEL)
        self.send = Mock(return_value=self.raw)

    def submit(self):
        with patch.object(host.request, 'prepare', return_value=self.fields):
            return host.submit(self.notebook, self.readback, self.send,
                               clock=lambda:1000)

    def evidence(self):
        self.submit()
        self.out = self.root/'output'; self.out.mkdir()
        def save(name, value):
            target = self.root/name
            target.write_text(json.dumps(value))
            return target
        source = {'metadata': {'id': 7, 'currentVersionNumber': 1, 'ref': host.request.KERNEL},
                  'blob': {'source': json.dumps(self.nb)}}
        snapshot = dict(before=source, after=source, status={'status': 'COMPLETE'})
        before = save('BEFORE.json', snapshot); after = save('AFTER.json', snapshot)
        source_path = save('SOURCE.json', source)
        terminal = save('TERMINAL.json', dict(kernel_id=7, version=1, ref=host.request.KERNEL,
                                            provider={'status': 'COMPLETE'}))
        body = save('LOG_BODY.json', [{'stream_name': 'stdout', 'time': 1, 'data': 'fixture'}])
        log = save('LOG_TRANSPORT.json', dict(request_method='GET',
            request_path='/v1/kernels/logs/stream/'+host.request.KERNEL, version_label='v1',
            http_status=200, content_type='application/json', response_bytes=body.stat().st_size,
            response_sha256=sha(body), observed_utc='2026-10-29T08:31:00+00:00'))
        save('output/PROVIDER_CLOCK.json', dict(candidate_id=host.CANDIDATE,
             automatic_replay=False, **{k:v for k,v in host.TIMING.items() if k!='operation_seconds'}))
        (self.out/'RESULTS.tar').write_bytes(b'archive bytes are a fixture, not scientific evidence')
        save('output/ARCHIVE.json', dict(sha256=sha(self.out/'RESULTS.tar'),
                                      bytes=(self.out/'RESULTS.tar').stat().st_size))
        self.acceptance = dict(status='PAIRED_FIT_AUDITED_HOST_CLOSURE_AND_RELEASE_NOT_CERTIFIED',
                               provider_identity_verified=True, kernel_id=7, version=1)
        self.audit = Mock(return_value=self.acceptance)
        self.args = dict(notebook=self.notebook, output=self.out, schedule=self.root/'schedule',
            dataset=self.root/'dataset', contract_path=self.root/'contract', before=before,
            after=after, log_receipt=log, log_body=body, terminal_path=terminal,
            source_path=source_path, audit=self.audit)

    def test_real_source403_blocks_before_owner_or_send(self):
        source403 = Path(__file__).resolve().parents[3]/'reports/project_status_20261029/continuation090/b1_source/RESULT.json'
        with self.assertRaisesRegex(ValueError, 'Full exact private overlay readback required'):
            host.submit(self.notebook, source403, self.send)
        self.assertFalse(self.lifecycle.exists())
        self.send.assert_not_called()

    def test_duplicate_fixed_transaction_never_sends_twice(self):
        self.submit()
        with self.assertRaisesRegex(ValueError, 'reconcile only'):
            self.submit()
        import inspect
        self.assertNotIn('lifecycle', inspect.signature(host.submit).parameters)
        self.assertNotIn('destination', inspect.signature(host.submit).parameters)
        self.send.assert_called_once()

    def test_stop_before_reservation(self):
        host.request_stop()
        with self.assertRaises(InterruptedError):
            self.submit()
        self.send.assert_not_called()
        self.assertFalse(self.lifecycle.exists())

    def test_unknown_submit_and_interruption_never_retries(self):
        self.send.side_effect = TimeoutError('unknown provider result')
        with self.assertRaises(TimeoutError):
            self.submit()
        with self.assertRaises(ValueError):
            self.submit()
        with self.assertRaises(FileNotFoundError):
            host.reconcile()
        self.assertEqual(host.read(self.lifecycle/'SAVE_ERROR.json')['status'], 'UNKNOWN_RECONCILE_NO_RETRY')
        self.send.assert_called_once()

    def test_stop_acquires_while_send_blocked_and_unknown_never_resends(self):
        import threading
        entered = threading.Event(); release = threading.Event(); errors = []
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
            # This must complete while send remains blocked, proving that no
            # task or STATE mutation lock is held through the provider call.
            host.request_stop()
            self.assertTrue(host.stop_paths()[0].exists())
            self.assertTrue((self.lifecycle/'SAVE_ATTEMPT.json').exists())
        finally:
            release.set(); thread.join(5)
        self.assertFalse(thread.is_alive())
        self.assertIsInstance(errors[0], TimeoutError)
        with self.assertRaises(InterruptedError):
            self.submit()
        self.send.assert_called_once()

    def test_malformed_saved_response_is_unknown_before_parse_and_never_replayed(self):
        self.send.return_value = {'unexpected': 'response retained'}
        with self.assertRaises(KeyError):
            self.submit()
        self.assertEqual(host.read(self.lifecycle/'SAVE_RESPONSE.json'), self.send.return_value)
        self.assertEqual(host.read(self.lifecycle/'SAVE_ERROR.json')['status'], 'UNKNOWN_RECONCILE_NO_RETRY')
        with self.assertRaises(ValueError):
            self.submit()
        self.send.assert_called_once()

    def test_partial_journal_intent_before_save_forbids_resend(self):
        original = host.journal.create
        def interrupted(*args, **kwargs):
            original(*args, **kwargs)
            raise OSError('interrupted after intent')
        with patch.object(host.journal, 'create', side_effect=interrupted):
            with self.assertRaises(OSError):
                self.submit()
        self.assertTrue((self.lifecycle/'INTENT.json').exists())
        with self.assertRaisesRegex(ValueError, 'reconcile only'):
            self.submit()
        self.send.assert_not_called()

    def test_saved_response_reconciliation_is_read_only_and_idempotent(self):
        self.submit()
        first = host.reconcile()
        self.assertEqual(first, host.reconcile())
        self.send.assert_called_once()

    def test_terminal_but_invalid_output_does_not_close(self):
        self.evidence()
        self.audit.side_effect = ValueError('missing prediction or bad restoration')
        with self.assertRaises(ValueError):
            host.close(**self.args)
        self.assertFalse((self.lifecycle/'TASK_COMMITTED.json').exists())
        self.assertFalse((self.lifecycle/'OBJECTIVE017_CLOSURE.json').exists())
        self.assertEqual(host.journal.read_state(self.lifecycle)['status'], 'SUBMITTED_UNVERIFIED')

    def test_complete_accepted_task_closes_once_without_account_release_claim(self):
        self.evidence()
        result = host.close(**self.args)
        self.assertEqual(result, host.close(**self.args))
        self.assertTrue(result['task_session_terminated'])
        self.assertEqual(result['account_resource_release'], 'UNKNOWN')
        self.assertFalse(result['interactive_sessions_enumerated'])
        self.assertEqual(self.audit.call_args.kwargs['submission'], self.lifecycle/'SAVE_RESPONSE.json')
        self.assertEqual(host.journal.read_state(self.lifecycle)['status'], 'COLLECTED_READY_FOR_ACCEPTANCE')
        self.send.assert_called_once()

    def test_stop_after_submission_collects_but_never_commits(self):
        self.evidence(); host.request_stop()
        with self.assertRaises(InterruptedError):
            host.close(**self.args)
        self.assertTrue((self.lifecycle/'OBJECTIVE017_CLOSURE.json').exists())
        self.assertFalse((self.lifecycle/'TASK_COMMITTED.json').exists())
        self.send.assert_called_once()

    def test_changed_exact_version_log_or_budget_rejected(self):
        self.evidence()
        original = host.read(self.args['after'])
        changed = copy.deepcopy(original); changed['after']['metadata']['currentVersionNumber'] = 2
        self.args['after'].write_text(json.dumps(changed))
        with self.assertRaisesRegex(ValueError, 'Exact source/version mismatch'):
            host.close(**self.args)
        self.args['after'].write_text(json.dumps(original))
        log = host.read(self.args['log_receipt']); log['version_label'] = 'v2'
        self.args['log_receipt'].write_text(json.dumps(log))
        with self.assertRaisesRegex(ValueError, 'persisted JSON transport'):
            host.close(**self.args)
        log['version_label'] = 'v1'; self.args['log_receipt'].write_text(json.dumps(log))
        clock_path = self.out/'PROVIDER_CLOCK.json'
        clock = host.read(clock_path); clock['setup_seconds'] = 901
        clock_path.write_text(json.dumps(clock))
        with self.assertRaisesRegex(ValueError, 'provider budget differs'):
            host.close(**self.args)
        self.assertFalse((self.lifecycle/'TASK_COMMITTED.json').exists())


if __name__ == '__main__':
    unittest.main()
