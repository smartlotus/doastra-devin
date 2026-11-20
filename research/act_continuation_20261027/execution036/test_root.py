"""Offline construction/refusal tests; never authenticates or accesses provider."""
import json
from pathlib import Path
import tempfile
import time
import unittest
import contextlib
from datetime import timedelta
from unittest.mock import Mock, MagicMock, patch
from . import root
from .observe import configured


class TestRoot(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.base = Path(self.temp.name)
        self.receipt = self.base/'bootstrap/private/READBACK.json'
        self.receipt.parent.mkdir(parents=True)
        expiry = time.time()+3600
        item = dict(sha256='a'*64, bytes=200)
        root.save(self.receipt, dict(version=1, private=True, full_byte_readback_verified=True,
            files={'access.json':item}, expires_at_epoch=expiry))
        root.save(self.receipt.parent/'INTENT.json', dict(ref=root.ACCESS,version=1,private=True,
            **item,expires_at_epoch=expiry))
        self.patch1=patch.object(root,'BASE',self.base); self.patch1.start()
        self.patch2=patch.object(root,'READBACK',self.receipt); self.patch2.start()

    def tearDown(self):
        self.patch2.stop(); self.patch1.stop(); self.temp.cleanup()

    def test_render_frozen_real_source_and_request(self):
        root.render(); fields=root.request_fields()
        self.assertEqual(fields['session_timeout_seconds'],2400)
        self.assertTrue(fields['enable_internet']); self.assertTrue(fields['is_private'])
        self.assertEqual(fields['dataset_data_sources'],[root.INPUT+'/1',root.ACCESS+'/1',root.ENVIRONMENT])
        code=''.join(json.loads(fields['text'])['cells'][0]['source']); compile(code,'fixture','exec')
        self.assertNotIn('access_token',code)
        self.assertEqual(root.sha(self.base/'rendered/input/source026.bin'),root.ARCHIVE_SHA)

    def test_source_tampering_refused(self):
        root.render(); (self.base/'rendered/input/source026.bin').write_bytes(b'changed')
        with self.assertRaises(ValueError):root.check()

    def test_missing_real_receipt_refused(self):
        self.receipt.unlink()
        with self.assertRaises(FileNotFoundError):root.render()
        self.assertFalse((self.base/'rendered').exists())

    def test_replay_before_provider(self):
        (self.base/'submission').mkdir(); api=Mock()
        with self.assertRaises(FileExistsError):root.submit(api)
        self.assertEqual(api.mock_calls,[])

    def test_stop_before_render(self):
        (self.base/'STOP').write_text('STOP')
        with self.assertRaises(RuntimeError):root.render()
        self.assertFalse((self.base/'rendered').exists())

    def test_expired_access_refuses_new_work(self):
        root.render()
        with patch.object(root.time,'time',return_value=time.time()+4000):
            root.check() # Retained bytes remain available for reconciliation.
            with self.assertRaises(TimeoutError):root.request_fields()

    def test_observer_isolated_and_version_pinned(self):
        from research.b1_objective017_deployment import observe as original
        before=original.KERNEL; module=configured()
        self.assertEqual(module.KERNEL,root.KERNEL); self.assertEqual(original.KERNEL,before)
        self.assertIn("sys.argv[1]+'/1'",module.STATUS_CODE)
        self.assertIn('act019_results026/',module.OUTPUT_CODE)
        self.assertNotIn('b1_objective017/',module.OUTPUT_CODE)
        self.assertNotIn('dataset_download',module.OUTPUT_CODE)

    def test_ambiguous_save_is_permanently_nonreplayable(self):
        root.render(); record=root.check()
        op=self.base/'source-publication'; op.mkdir()
        root.save(op/'READBACK.json',dict(ref=root.INPUT+'/1',private=True,
            full_byte_readback_verified=True,files={k:v for k,v in record['files'].items() if k!='dataset-metadata.json'}))
        api=MagicMock(); client=api.build_kaggle_client.return_value.__enter__.return_value
        service=client.kernels.kernels_api_client
        quota=service.get_accelerator_quota_statistics.return_value.gpu_quota
        for key,value in [('total_time_allowed',10000),('time_used',100),('time_reserved',0)]:
            setattr(quota,key,timedelta(seconds=value))
        service.save_kernel.side_effect=RuntimeError('synthetic signed URL must not be persisted')
        with patch('research.b1_remaining_kaggle_20261025.dataset_transport.metadata',return_value=dict(private=True,version=1)), \
             patch('research.can_kaggle_20261026.dispatch032.provider_compat.absent'), \
             patch('research.can_kaggle_20261026.dispatch032.provider_compat.single_save_transport',side_effect=lambda unused:contextlib.nullcontext()), \
             patch('research.b1_objective017_deployment.request.sdk_request',return_value=object()), \
             patch.object(root,'bootstrap',return_value=Mock(quiet=contextlib.nullcontext)):
            with self.assertRaises(RuntimeError): root.submit(api)
        self.assertEqual(service.save_kernel.call_count,1)
        raw=(self.base/'submission/UNKNOWN.json').read_text()
        self.assertNotIn('signed URL',raw)
        with self.assertRaises(FileExistsError):root.submit(api)
        self.assertEqual(service.save_kernel.call_count,1)


if __name__=='__main__':unittest.main()
