"""Offline regression for the root launch entry; no provider or network call."""
import json
import tempfile
import unittest
from pathlib import Path

from research.act_continuation_20261027.recovery351.deployment003_launch import launch


class LaunchEntryTests(unittest.TestCase):
    def test_notebook_code_compiles_with_json_booleans(self):
        value = dict(packet={'sha256': '0' * 64}, cold={'sha256': '1' * 64},
                     input_dataset='lotus30/input', grant_dataset='lotus30/grant')
        assignment = dict(status='ROOT_VERIFIED', task_id='T', source_packet_sha256='0' * 64,
                          resource_admitted=True, replacement=False,
                          provider_observation_sha256='2' * 64,
                          endpoint='lotus30/k/version/1',
                          notebook_uuid='11111111-1111-4111-8111-111111111111')
        notebook = launch._notebook(value, assignment, assignment['notebook_uuid'])
        code = ''.join(notebook['cells'][0]['source'])
        compile(code, '<notebook>', 'exec')
        self.assertIn('.tar.bin', code)
        self.assertNotIn('= false', code)

    def test_notebook_preserves_vm_logs_and_exit_code(self):
        value = dict(packet={'sha256': '0' * 64}, cold={'sha256': '1' * 64},
                     input_dataset='lotus30/input', grant_dataset='lotus30/grant')
        assignment = dict(status='ROOT_VERIFIED', task_id='T', source_packet_sha256='0' * 64,
                          resource_admitted=True, replacement=False,
                          provider_observation_sha256='2' * 64,
                          endpoint='lotus30/k/version/1',
                          notebook_uuid='11111111-1111-4111-8111-111111111111')
        code = ''.join(launch._notebook(value, assignment,
                                        assignment['notebook_uuid'])['cells'][0]['source'])
        self.assertIn('check=False).returncode', code)
        self.assertIn('RESTORE.log', code)
        self.assertIn('outer_stdout.log', code)
        self.assertIn('recovery351_terminal', code)
        self.assertIn('raise SystemExit(code)', code)
        self.assertEqual(code.count('check=False'), 1)
        # Execute the generated collector against the real nested layout. A string
        # presence check missed the earlier home-versus-cold path error.
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory) / 'home'
            out = Path(directory) / 'output'
            cold = home / 'cold'
            cold.mkdir(parents=True)
            out.mkdir()
            (cold / 'STOP').touch()
            (cold / 'RESTORE.log').write_bytes(b'restore detail')
            (home / 'RUNTIME.private.log').write_bytes(b'runtime detail')
            (cold / 'recovery351_terminal').mkdir()
            (cold / 'recovery351_terminal' / 'PROVIDER.json').write_text('{}')
            collector = code[code.index('names = ['):code.index('if code:')]
            exec(collector, dict(home=home, out=out, json=json))
            self.assertTrue(json.loads((out / 'vm_STOP.json').read_text())['exists'])
            self.assertEqual((out / 'vm_RESTORE.log').read_bytes(), b'restore detail')
            self.assertEqual((out / 'vm_RUNTIME.private.log').read_bytes(), b'runtime detail')
            self.assertEqual((out / 'vm_terminal__PROVIDER.json').read_text(), '{}')

    def test_cpu_request_has_no_gpu_or_t4_shape(self):
        with tempfile.TemporaryDirectory() as directory:
            old_state, old_cap = launch.STATE, launch.CAP
            launch.STATE = Path(directory)
            launch.CAP = 7200
            (Path(directory) / 'notebook.ipynb').write_text('{"cells":[]}')
            try:
                request = launch._request(dict(ref='lotus30/k', inputs=[]), gpu=False).to_dict()
            finally:
                launch.STATE, launch.CAP = old_state, old_cap
        self.assertFalse(request['enableGpu'])
        self.assertEqual(request['sessionTimeoutSeconds'], 7200)
        self.assertIsNone(request.get('machineShape'))

    def test_gpu_request_keeps_t4_shape(self):
        with tempfile.TemporaryDirectory() as directory:
            old_state, old_cap = launch.STATE, launch.CAP
            launch.STATE = Path(directory)
            launch.CAP = 37810
            (Path(directory) / 'notebook.ipynb').write_text('{"cells":[]}')
            try:
                request = launch._request(dict(ref='lotus30/k', inputs=[]), gpu=True).to_dict()
            finally:
                launch.STATE, launch.CAP = old_state, old_cap
        self.assertTrue(request['enableGpu'])
        self.assertEqual(request['sessionTimeoutSeconds'], 37810)
        self.assertEqual(request['machineShape'], 'NvidiaTeslaT4')

    def test_host_env_pins_provider_proxy_and_keeps_other_vars(self):
        import os
        old = {k: os.environ.get(k) for k in ('HTTPS_PROXY', 'HTTP_PROXY', 'NO_PROXY', 'ACT_KEEP_ME')}
        os.environ['HTTPS_PROXY'] = 'http://stale.invalid:1'
        os.environ['ACT_KEEP_ME'] = 'kept'
        try:
            env = launch.host_env()
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        self.assertEqual(env['HTTPS_PROXY'], launch.PROVIDER_PROXY)
        self.assertEqual(env['HTTP_PROXY'], launch.PROVIDER_PROXY)
        self.assertIn('127.0.0.1', env['NO_PROXY'])
        self.assertEqual(env['ACT_KEEP_ME'], 'kept')
        self.assertEqual(launch.PROVIDER_PROXY, 'http://127.0.0.1:7897')
        self.assertEqual(env['ACT_PRODUCER_ROUTE'], 'EXISTING_LOOPBACK_PROXY')


if __name__ == '__main__':
    unittest.main()
