import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from . import collect as module


class CollectionTests(unittest.TestCase):
    def test_full_archive_provider_readback_and_corruption(self):
        import hashlib
        for corrupt in (False, True):
            with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[3] / 'reports/can_kaggle_20261026/continuation014') as root:
                class API:
                    def kernels_output(self, ref, **kwargs):
                        folder = Path(kwargs['path'])/'can_cpu012_engineering014'
                        folder.mkdir(exist_ok=True)
                        if 'RECOVERY' in kwargs['file_pattern']:
                            path=folder/'RECOVERY.tar'
                            path.write_bytes(b'bad' if corrupt else b'complete-environment-fixture')
                        else:
                            path=folder/'RECOVERY.json'
                            path.write_text(json.dumps(dict(status='FULL_TREE_ARCHIVED_AND_READBACK_VERIFIED',
                                bytes=len(b'complete-environment-fixture'),
                                sha256=hashlib.sha256(b'complete-environment-fixture').hexdigest(),
                                installed_environment_present=True)))
                        return [str(path)], None
                with patch.object(module,'identity',return_value='COMPLETE'):
                    args=(API(),dict(ref='lotus30/can-cpu-restore012'),{},Path(root)/'download')
                    if corrupt:
                        with self.assertRaises(ValueError): module.collect_engineering(*args,query=lambda ref:{})
                        self.assertFalse((Path(root)/'download/FULL_ARCHIVE_READBACK.json').exists())
                    else:
                        result=module.collect_engineering(*args,query=lambda ref:{})
                        self.assertTrue(result['installed_environment_present'])
                        self.assertFalse(result['resource_release_verified'])

    def test_real_file_and_terminal_brackets(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[3] / 'reports/can_kaggle_20261026/continuation014') as root:
            class API:
                def kernels_output(self, ref, **kwargs):
                    file = Path(kwargs['path']) / 'can_runtime012/reports/FAILURE_1.json'
                    file.parent.mkdir(parents=True)
                    file.write_text('{"partial_retained":true}')
                    return [str(file)], None
            with patch.object(module, 'identity', return_value='ERROR') as identity:
                result = module.collect(API(), dict(ref='lotus30/can-cpu-restore012'), {},
                    Path(root) / 'download', query=lambda ref: {'terminal': 'fixture'})
                self.assertEqual(identity.call_count, 2)
            self.assertEqual(result['provider_status'], 'ERROR')
            self.assertFalse(result['resource_release_verified'])
            self.assertEqual(len(result['files']), 1)
            self.assertTrue((Path(root) / 'download/DOWNLOAD.json').is_file())

    def test_wrong_task_rejected_before_api(self):
        with self.assertRaises(ValueError):
            module.collect(None, dict(ref='lotus30/other'), {}, Path('.'))

    def test_pattern_keeps_raw_logs_excludes_installed_tree(self):
        import re
        self.assertTrue(re.fullmatch(module.PATTERN, 'can_runtime012/restore/work/cache/pip_check.log'))
        self.assertFalse(re.fullmatch(module.PATTERN, 'can_runtime012/restore/work/venv/lib/large.bin'))


if __name__ == '__main__':
    unittest.main()
