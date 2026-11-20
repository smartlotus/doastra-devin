import unittest
from .submit_segment import admission, submit


class SubmitGuardTests(unittest.TestCase):
    def test_full_scope_shortfall_blocks_partial_launch(self):
        result=admission({'total_seconds':108000,'used_seconds':15698.15244,'reserved_seconds':0})
        self.assertFalse(result['admitted']);self.assertEqual(result['required_seconds'],105600)

    def test_refresh_can_admit_frozen_full_scope(self):
        result=admission({'total_seconds':200000,'used_seconds':1000,'reserved_seconds':0})
        self.assertTrue(result['admitted']);self.assertEqual(result['units'],44)

    def test_legacy_submit_cannot_launch_after_quota_refresh(self):
        with self.assertRaisesRegex(RuntimeError,'dispatch retired'):
            submit()


if __name__=='__main__':unittest.main()
