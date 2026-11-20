import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from .output_download import download_curl


class NativeOutputTests(unittest.TestCase):
    def test_exact_resume_with_verified_tls_and_secret_not_on_argv(self):
        with patch('research.b1_remaining_kaggle_20261025.output_download.subprocess.run',
                   return_value=SimpleNamespace(returncode=0)) as run:
            download_curl('https://storage.googleapis.com/fixture?signature=private', Path('fixture.tar'))
            argv = run.call_args.args[0]
            self.assertNotIn('private', repr(argv))
            self.assertNotIn('--insecure', argv)
            self.assertIn('--http1.1', argv)
            self.assertEqual(argv[argv.index('--tls-max')+1], '1.2')
            self.assertEqual(argv[argv.index('--continue-at')+1], '-')
            self.assertIn(b'signature=private', run.call_args.kwargs['input'])

    def test_injected_url_never_calls_transport(self):
        with patch('research.b1_remaining_kaggle_20261025.output_download.subprocess.run') as run:
            for url in ('http://example.com', 'https://example.com/"\ninsecure'):
                with self.assertRaises(ValueError): download_curl(url, Path('fixture.tar'))
            run.assert_not_called()

    def test_transport_failure_keeps_partial_and_falls_back_once(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2]/'.runtime') as folder:
            target = Path(folder)/'partial.tar'; target.write_bytes(b'known-prefix')
            with patch('research.b1_remaining_kaggle_20261025.output_download.subprocess.run',
                       return_value=SimpleNamespace(returncode=56)) as run, patch(
                       'research.b1_remaining_kaggle_20261025.output_download.download_resumable') as fallback:
                download_curl('https://example.com/fixture', target)
                self.assertEqual(target.read_bytes(), b'known-prefix')
                self.assertEqual(run.call_count, 1)
                self.assertEqual(fallback.call_count, 1)
                self.assertEqual(fallback.call_args.kwargs, {'attempts':1})


if __name__ == '__main__': unittest.main()
