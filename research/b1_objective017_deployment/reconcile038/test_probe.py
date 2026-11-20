import contextlib
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from . import probe


class ProbeTests(unittest.TestCase):
    def api(self, info=None, error=None):
        method = Mock(return_value=NS(info=info, error_message=''), side_effect=error)
        api = NS(build_kaggle_client=lambda: contextlib.nullcontext(
            NS(datasets=NS(dataset_api_client=NS(get_dataset_metadata=method)))))
        return api, method

    def test_private_metadata_is_not_admission_or_readback(self):
        api, method = self.api(NS(owner_user='lotus30', dataset_slug=probe.REF.split('/')[1],
                                 is_private=True, dataset_id=123))
        with patch.object(probe, 'request', return_value='request'):
            result = probe.probe(api)
        method.assert_called_once_with('request')
        self.assertEqual(result['observation'], 'EXACT_PRIVATE_METADATA_ACCESSIBLE')
        self.assertEqual(result['status'], 'PUBLICATION_UNKNOWN_NO_REPLAY')
        self.assertFalse(result['kernel_admitted'])

    def test_403_404_and_disconnect_never_prove_absence_or_leak_text(self):
        for code in (403, 404, None):
            error = RuntimeError('secret signed upload URL')
            error.response = NS(status_code=code)
            api, method = self.api(error=error)
            with patch.object(probe, 'request', return_value='request'):
                result = probe.probe(api)
            self.assertEqual(result['status'], 'PUBLICATION_UNKNOWN_NO_REPLAY')
            self.assertNotIn('secret', json.dumps(result))
            self.assertEqual(method.call_count, 1)

    def test_identity_or_public_dataset_rejected(self):
        for owner, private in [('other', True), ('lotus30', False)]:
            api, _ = self.api(NS(owner_user=owner, dataset_slug=probe.REF.split('/')[1],
                                is_private=private, dataset_id=123))
            with patch.object(probe, 'request', return_value='request'):
                self.assertEqual(probe.probe(api)['observation'], 'IDENTITY_OR_PRIVACY_MISMATCH')

    def test_timeout_has_one_child_and_preserves_destination(self):
        output_root = probe.ROOT / 'reports/project_status_20261028/b1_reconcile038'
        with tempfile.TemporaryDirectory(dir=output_root) as temporary:
            destination = Path(temporary) / 'query'
            runner = Mock(side_effect=subprocess.TimeoutExpired('probe', 60, stderr='secret'))
            result = probe.run(destination, runner=runner)
            self.assertEqual(result['error_type'], 'TimeoutExpired')
            self.assertNotIn('secret', (destination / 'RESULT.json').read_text())
            with self.assertRaises(FileExistsError):
                probe.run(destination, runner=runner)
            runner.assert_called_once()
            self.assertEqual(runner.call_args.kwargs['timeout'], 60)


if __name__ == '__main__':
    unittest.main()
