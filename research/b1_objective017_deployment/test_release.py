import unittest
from .release import classify
from .request import KERNEL


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        self.submission = {'ref': '/code/'+KERNEL, 'versionNumber': 1, 'kernelId': 7}
        self.source = {'metadata': {'id': 7, 'currentVersionNumber': 1}}

    def test_zero_quota_does_not_override_running(self):
        result = classify(self.submission, self.source, {'status': 'RUNNING'},
                          {'gpuQuota': {'timeReserved': '0s'}})
        self.assertFalse(result['release_verified'])

    def test_terminal_requires_known_zero_and_is_not_science_acceptance(self):
        for quota in ({}, {'gpuQuota': {'timeReserved': '300s'}}):
            self.assertFalse(classify(self.submission, self.source, {'status': 'ERROR'}, quota)['release_verified'])
        result = classify(self.submission, self.source, {'status': 'ERROR'},
                          {'gpuQuota': {'timeReserved': '0s'}})
        self.assertTrue(result['release_verified'])
        self.assertFalse(result['scientific_acceptance'])

    def test_changed_provider_version_rejected(self):
        self.source['metadata']['currentVersionNumber'] = 2
        with self.assertRaises(ValueError):
            classify(self.submission, self.source, {'status': 'COMPLETE'},
                     {'gpuQuota': {'timeReserved': '0s'}})


if __name__ == '__main__':
    unittest.main()
