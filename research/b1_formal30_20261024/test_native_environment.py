import unittest
from unittest.mock import Mock
from .native_environment import native_lock_without_fsspec,restore


class NativeEnvironmentTests(unittest.TestCase):
    def test_remove_only_known_conflict_keep_hashes(self):
        text='mujoco==3.3.7 --hash=sha256:abc\nfsspec==2026.9.0 --hash=sha256:def\nnumpy==2.2.6 --hash=sha256:ghi\n'
        self.assertEqual(native_lock_without_fsspec(text),
                         'mujoco==3.3.7 --hash=sha256:abc\nnumpy==2.2.6 --hash=sha256:ghi\n')
        for changed in (text.replace('2026.9.0','2026.8.0'),text+text,text.replace('fsspec==','other==')):
            with self.subTest(lock=changed),self.assertRaises(ValueError):native_lock_without_fsspec(changed)

    def test_archive_drift_rejected_before_provider_or_install(self):
        objects=Mock();boundary=Mock()
        inputs=dict(native_environment=dict(bytes=34088960,sha256='changed'),
                    native_psutil_supplement=dict(bytes=163840,sha256='changed'))
        with self.assertRaisesRegex(ValueError,'Original native'):
            restore('.',objects,boundary,inputs)
        objects.get.assert_not_called();boundary.ensure.assert_not_called()


if __name__=='__main__':unittest.main()
