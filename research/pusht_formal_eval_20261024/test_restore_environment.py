import unittest
from pathlib import PurePosixPath as Path
from .restore_environment import native_lock_without_fsspec,install_command,native_command

class LockTests(unittest.TestCase):
    def test_native_pin_and_continuation_removed_other_hashes_preserved(self):
        source='mujoco==3.3.7 --hash=sha256:abc\nfsspec==2026.9.0 \\\n --hash=sha256:def\nPyOpenGL==3.1.10 --hash=sha256:123\n'
        result=native_lock_without_fsspec(source)
        self.assertEqual(result,'mujoco==3.3.7 --hash=sha256:abc\nPyOpenGL==3.1.10 --hash=sha256:123\n')

    def test_changed_or_duplicate_pin_refused(self):
        for text in ['mujoco==3.3.7','fsspec==2027.1.0','fsspec==2026.9.0\nfsspec==2026.9.0']:
            with self.assertRaises(ValueError):native_lock_without_fsspec(text)

    def test_two_hash_locked_offline_stages_preserve_training_resolution(self):
        training=install_command(Path('/venv/python'),Path('/training'))
        native=native_command(Path('/venv/python'),Path('/native'),Path('/derived.lock'))
        self.assertEqual(training[training.index('-r')+1],'/training/linux_requirements.lock')
        self.assertNotIn('--no-deps',training)
        self.assertIn('--no-deps',native)
        self.assertEqual(native[native.index('-r')+1],'/derived.lock')
        for argv in [training,native]:
            self.assertIn('--no-index',argv);self.assertIn('--require-hashes',argv)

if __name__=='__main__':unittest.main()
