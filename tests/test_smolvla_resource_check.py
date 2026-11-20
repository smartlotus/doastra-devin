"""CPU-only resource preflight diagnostics; no worker/model execution."""
import unittest
from unittest.mock import patch

from research.smolvla_compact import control_support


CONTRACT={'caps': {'output_bytes': 1, 'free_floor_bytes': 1,
                   'host_available_min_bytes': 1, 'VRAM_free_min_MiB': 1}}


class ResourceCheckTests(unittest.TestCase):
    def test_missing_gpu_probe_is_structured_failure(self):
        with patch.object(control_support.subprocess, 'check_output',
                          side_effect=FileNotFoundError('nvidia-smi')):
            with patch('psutil.process_iter', return_value=[]):
                result=control_support.inspect_resources(CONTRACT)
        self.assertFalse(result['pass'])
        self.assertIsNone(result['gpu_free_MiB'])
        self.assertTrue(any('GPU probe unavailable' in error for error in result['errors']))

    def test_malformed_gpu_probe_is_structured_failure(self):
        with patch.object(control_support.subprocess, 'check_output', return_value='not,a,number\n'):
            with patch('psutil.process_iter', return_value=[]):
                result=control_support.inspect_resources(CONTRACT)
        self.assertFalse(result['pass'])
        self.assertTrue(any('malformed' in error for error in result['errors']))


if __name__=='__main__':
    unittest.main()
