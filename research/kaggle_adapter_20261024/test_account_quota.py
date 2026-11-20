import unittest
from datetime import timedelta
from types import SimpleNamespace

from .account import normalized_quota


class QuotaTests(unittest.TestCase):
    def test_retains_days_and_fractional_seconds(self):
        gpu = SimpleNamespace(time_used=timedelta(seconds=3969.621),
                              time_reserved=timedelta(0),
                              total_time_allowed=timedelta(hours=30),
                              minimum_time_allowed=timedelta(hours=30))
        quota = SimpleNamespace(gpu_quota=gpu, tpu_quota=None,
            to_dict=lambda: {'gpuQuota': {'timeUsed': '3969.621.0s',
                                          'totalTimeAllowed': '21600s'}})
        value = normalized_quota(quota)['gpuQuota']
        self.assertEqual(value['timeUsed'], '3969.621s')
        self.assertEqual(value['totalTimeAllowed'], '108000s')
        self.assertEqual(value['timeReserved'], '0s')


if __name__ == '__main__':
    unittest.main()
