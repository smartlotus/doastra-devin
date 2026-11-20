import json
import unittest
from pathlib import Path

from research.state_robust_visual_control_20261018 import p2_worker


class P2WorkerTests(unittest.TestCase):
    def test_prepare_is_source_aware_and_no_launch(self):
        result = p2_worker.prepare()
        self.assertEqual(result['status'], 'PREPARED_SOURCE_AWARE_P2_NOT_LAUNCHED')
        self.assertFalse(result['execution_enabled'])
        self.assertFalse(result['launch_authorized'])
        self.assertEqual(result['models'], 8)
        self.assertEqual(result['evaluation_units'], 800)
        self.assertEqual(result['cuda_calls'], 0)
        self.assertEqual(result['optimizer_updates'], 0)

    def test_run_fails_closed(self):
        with self.assertRaisesRegex(RuntimeError, 'execution is disabled'):
            p2_worker.run()


if __name__ == '__main__':
    unittest.main(verbosity=2)
