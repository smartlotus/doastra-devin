"""Operator refusal/status contracts;no provider mutation or real launch."""
import copy
import importlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

TASK=Path(__file__).resolve().parents[2];sys.path.insert(0,str(TASK/'research/ab_a_next'))
op=importlib.import_module('operate_native_qualification_003')


class OperatorTests(unittest.TestCase):
    def test_output_archive_on_later_page_is_found_and_repeated_token_refused(self):
        request = SimpleNamespace(page_token='')
        receipt = SimpleNamespace(file_name='receipt.json')
        archive = SimpleNamespace(file_name='archive.tar.gz')
        class Client:
            def list_kernel_session_output(self, query):
                if not query.page_token:
                    return SimpleNamespace(files=[receipt], next_page_token='next')
                return SimpleNamespace(files=[archive], next_page_token='')
        self.assertEqual(op.output_files(Client(), request), {'receipt.json': receipt, 'archive.tar.gz': archive})
        class RepeatingClient:
            def list_kernel_session_output(self, query):
                return SimpleNamespace(files=[], next_page_token='loop')
        with self.assertRaisesRegex(ValueError, 'Repeated'):
            op.output_files(RepeatingClient(), SimpleNamespace(page_token=''))

    def setUp(self):
        local=TASK/'.ops/local';local.mkdir(exist_ok=True,parents=True)
        self.temp=tempfile.TemporaryDirectory(prefix='native-operator-fixture-',dir=local);self.root=Path(self.temp.name)
        self.scope=patch.object(op,'FOLDER',self.root);self.scope.start()
    def tearDown(self):self.scope.stop();self.temp.cleanup()

    def test_exact_prepared_source_and_persistent_authority_are_usable(self):
        proposal,spec=op.prepared();self.assertEqual(spec['run_id'],op.RUN)
        self.assertTrue(op.guard()['subsequent_a_line_stage_execution'])
        self.assertFalse(proposal['resource_bound'])

    def test_low_quota_never_creates_save_or_freeze_and_can_be_rechecked(self):
        resource=dict(observed_utc='test',raw_provider_quota={'gpuQuota':'fixture'},remaining_gpu_seconds=209.729)
        with patch.object(op,'quota',return_value=resource),patch.object(op,'drive_destination') as drive:
            for _ in range(2):
                value=op.launch(object());self.assertEqual(value['status'],'RESOURCE_WAIT');self.assertFalse(value['Save_attempted'])
            drive.assert_not_called()
        self.assertFalse((self.root/'SAVE_ATTEMPT.json').exists());self.assertFalse((self.root/'FREEZE.json').exists())
        self.assertEqual(len(list((self.root/'resource_observations').iterdir())),2)

    def test_uncertain_save_refuses_before_any_quota_or_retry(self):
        op.write(self.root/'SAVE_ATTEMPT.json',{'original':'must reconcile'})
        with patch.object(op,'quota') as quota,self.assertRaises(FileExistsError):op.launch(object())
        quota.assert_not_called()

    def test_submission_pause_has_no_live_cloud_effect_and_status_is_read_only(self):
        value=op.submissions(True);self.assertTrue(value['submissions_paused'])
        request=op.read(self.root/'SUBMISSIONS_PAUSED.json');self.assertFalse(request['live_cloud_worker_affected'])
        before=set(self.root.iterdir());self.assertFalse(op.local_status()['live_manual_cloud_STOP_qualified'])
        self.assertEqual(set(self.root.iterdir()),before)
        with self.assertRaises(RuntimeError):op.guard(launch=True)
        self.assertFalse(op.submissions(False)['submissions_paused']);self.assertTrue(op.guard(launch=True))

    def test_named_stop_does_not_stop_other_run_but_global_or_exact_stop_refuses(self):
        path=self.root/'STOP.json';path.write_text(json.dumps({'run_id':'other-run'}));self.assertTrue(op.guard())
        path.write_text(json.dumps({'run_id':op.RUN}))
        with self.assertRaises(RuntimeError):op.guard()


if __name__=='__main__':unittest.main()
