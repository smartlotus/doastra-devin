from pathlib import Path
import unittest
from runtime_environment import clean_can_environment, isolated_runner


class EnvironmentTests(unittest.TestCase):
    def test_reuses_clean_environment_without_losing_can_binding(self):
        inherited = dict(PYTHONHOME='/host', PYTHONPATH='/host/injected', LD_PRELOAD='/host/patch.so',
                         LD_LIBRARY_PATH='/host/libs', CAN_ACCESS_TOKEN_FILE='/private/opaque-path',
                         CAN_NATIVE_CONTRACT_SHA256='abc', MUJOCO_GL='osmesa', OTHER='preserved')
        env = clean_can_environment('runtime', 'can-source', inherited)
        for key in ('PYTHONHOME', 'LD_PRELOAD'): self.assertNotIn(key, env)
        self.assertEqual(env['PYTHONPATH'], str(Path('can-source').resolve()))
        self.assertEqual(env['CAN_ACCESS_TOKEN_FILE'], inherited['CAN_ACCESS_TOKEN_FILE'])
        self.assertEqual(env['CAN_NATIVE_CONTRACT_SHA256'], 'abc')
        self.assertEqual(env['MUJOCO_GL'], 'osmesa')
        self.assertEqual(env['OTHER'], 'preserved')
        self.assertEqual(inherited['PYTHONHOME'], '/host')

    def test_runner_preserves_original_command_and_exit(self):
        calls = []
        def recorder(argv, **kwargs):
            calls.append((argv, kwargs)); return 'synthetic-return'
        runner = isolated_runner('runtime', 'can-source', recorder)
        argv = ['exact-venv-python', '-B', 'original-supervisor', 'can-base']
        self.assertEqual(runner(argv, env={'PYTHONHOME': '/host'}, start_new_session=True), 'synthetic-return')
        self.assertEqual(calls[0][0], argv)
        self.assertTrue(calls[0][1]['start_new_session'])
        self.assertNotIn('PYTHONHOME', calls[0][1]['env'])


if __name__ == '__main__': unittest.main()
