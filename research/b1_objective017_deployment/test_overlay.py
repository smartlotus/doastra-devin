import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import Mock, patch

from . import overlay


class OverlayTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=overlay.BASE)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.folder = self.root/'upload'; self.folder.mkdir()
        (self.folder/'PAIR_BINDING.json').write_bytes(b'{}')
        (self.folder/'pair_source.bin').write_bytes(b'source')
        (self.folder/'dataset-metadata.json').write_text(json.dumps({'id': overlay.REF}))
        self.files = {n: overlay.identity(self.folder/n) for n in ('PAIR_BINDING.json', 'pair_source.bin')}

    def test_publication_once_and_uncertain_write_not_retried(self):
        api = Mock()
        api.dataset_create_new.side_effect = TimeoutError()
        original = api.with_retry
        operation = self.root/'publish'
        with patch.object(overlay, 'verify_files', return_value=self.files):
            with self.assertRaises(TimeoutError):
                overlay.publish(api, self.folder, operation)
            with self.assertRaises(FileExistsError):
                overlay.publish(api, self.folder, operation)
        api.dataset_create_new.assert_called_once()
        self.assertIs(api.with_retry, original)
        self.assertEqual(json.loads((operation/'ERROR.json').read_bytes())['status'], 'UNKNOWN_RECONCILE_NO_RETRY')

    def test_readback_checks_actual_provider_bytes(self):
        operation = self.root/'publish'; operation.mkdir()
        (operation/'INTENT.json').write_text(json.dumps({'ref': overlay.REF, 'private': True, 'files': self.files}))
        api = Mock()
        def download(ref, name, path, **kwargs):
            shutil.copyfile(self.folder/name, Path(path)/name)
        api.dataset_download_file.side_effect = download
        with patch.object(overlay, 'metadata', return_value={'private': True, 'version': 1}), patch.object(
                overlay, 'indexed_files', return_value={k:v['bytes'] for k,v in self.files.items()}):
            result = overlay.reconcile(api, operation)
            self.assertEqual(result['status'], 'PRIVATE_VERSION1_FULL_BYTES_VERIFIED')
            # The output is a hardlink to the retained download; corrupting it
            # must invalidate reuse, not cause silent overwrite or redownload.
            (operation/'readback/pair_source.bin').write_bytes(b'broken')
            with self.assertRaises(ValueError):
                overlay.reconcile(api, operation)
            self.assertEqual(api.dataset_download_file.call_count, 2)

    def test_real_packet_matches_reviewed_receipt(self):
        files = overlay.verify_files(overlay.BASE/'packet001')
        self.assertEqual(files['pair_source.bin']['bytes'], 50186240)


if __name__ == '__main__':
    unittest.main()
