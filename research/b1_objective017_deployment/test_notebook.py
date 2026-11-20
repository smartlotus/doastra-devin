import ast
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import Mock

from .notebook import BOOTSTRAP, CODE, build


class NotebookTests(unittest.TestCase):
    def test_bootstrap_real_subprocess_verifies_and_rejects_changed_asset(self):
        parent = Path(__file__).resolve().parents[2] / '.runtime/b1_objective017_deployment'
        with tempfile.TemporaryDirectory(dir=parent) as temp:
            root = Path(temp)
            inputs = root / 'input'; inputs.mkdir()
            source = inputs / 'pair_source.bin'
            payload = b'{"runtime_requirements": {}}'
            sha = lambda data: hashlib.sha256(data).hexdigest()
            with tarfile.open(source, 'w') as archive:
                info = tarfile.TarInfo('PAIR_CONTRACT.json'); info.size = len(payload)
                archive.addfile(info, io.BytesIO(payload))
            (inputs / 'training.bin').write_bytes(b'data')
            (inputs / 'manifest.json').write_bytes(b'{}')
            binding = {'candidate_id': 'test', 'source_sha256': sha(source.read_bytes()),
                       'source_bytes': source.stat().st_size,
                       'source_members': {'PAIR_CONTRACT.json': sha(payload)},
                       'reuse_remote_assets': {'training.bin': {'sha256': sha(b'data'), 'bytes': 4}}}
            raw = json.dumps(binding).encode()
            (inputs / 'PAIR_BINDING.json').write_bytes(raw)
            for corrupt in (False, True):
                base = root / ('bad' if corrupt else 'good'); base.mkdir()
                if corrupt:
                    (inputs / 'training.bin').write_bytes(b'evil')
                prefix = (f'from pathlib import Path\nbase=Path({str(base)!r})\nroot=base\n'
                          f'BINDING_SHA={sha(raw)!r}\nCANDIDATE_ID="test"\nENV_SHA={sha(b"{}")!r}\n')
                code = prefix + BOOTSTRAP.replace("Path('/kaggle/input')", f'Path({str(inputs)!r})')
                result = subprocess.run([sys.executable, '-B', '-c', code], capture_output=True, timeout=10)
                self.assertEqual(result.returncode == 0, not corrupt, result.stderr.decode())
                self.assertEqual((base / 'INPUTS_VERIFIED.json').exists(), not corrupt)

    def test_operation_guard_caps_wait_and_stops_without_replay(self):
        tree = ast.parse(CODE)
        fn = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'bounded')
        module = ast.Module(body=[fn], type_ignores=[])
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2] / '.runtime/b1_objective017_deployment') as temp:
            process = Mock(returncode=0)
            process.wait.side_effect = [subprocess.TimeoutExpired('test', 270), None]
            process.poll.return_value = None
            process.pid = 123
            runner = Mock(Popen=Mock(return_value=process), TimeoutExpired=subprocess.TimeoutExpired, STDOUT=subprocess.STDOUT)
            os_mock = Mock()
            import signal
            ns = dict(time=Mock(monotonic=Mock(return_value=100)), subprocess=runner,
                      os=os_mock, signal=signal, root=Path(temp), base=Path(temp), env={})
            exec(compile(module, 'bounded-test', 'exec'), ns)
            with self.assertRaises(TimeoutError):
                ns['bounded'](['test'], 1000, 'archive.log', operation_seconds=300)
            self.assertEqual(process.wait.call_args_list[0].kwargs['timeout'], 270)
            runner.Popen.assert_called_once()
            os_mock.killpg.assert_called_once_with(123, signal.SIGINT)

    def test_build_embeds_bootstrap_and_refuses_overwrite(self):
        parent = Path(__file__).resolve().parents[2] / '.runtime/b1_objective017_deployment'
        with tempfile.TemporaryDirectory(dir=parent) as temp:
            packet = Path(temp)
            (packet / 'PAIR_BINDING.json').write_text('{"candidate_id":"test"}')
            target = packet / 'test.ipynb'
            source = build(packet, target)
            compile(source, 'notebook', 'exec')
            self.assertIn('BOOTSTRAP=', source)
            with self.assertRaises(FileExistsError):
                build(packet, target)

    def test_built_notebook_declares_a_kernel_and_cell_id(self):
        # Kaggle runs notebooks through papermill, which aborts with
        # "No kernel name found in notebook and no override provided" when
        # metadata has no kernelspec; nbformat minor 5 also needs a cell id.
        parent = Path(__file__).resolve().parents[2] / '.runtime/b1_objective017_deployment'
        with tempfile.TemporaryDirectory(dir=parent) as temp:
            packet = Path(temp)
            (packet / 'PAIR_BINDING.json').write_text('{"candidate_id":"test"}')
            target = packet / 'kernelspec.ipynb'
            build(packet, target)
            notebook = json.loads(target.read_bytes())
            kernelspec = notebook['metadata'].get('kernelspec')
            self.assertIsInstance(kernelspec, dict, 'metadata.kernelspec is required')
            self.assertEqual(kernelspec.get('name'), 'python3')
            self.assertEqual(notebook['metadata']['language_info']['name'], 'python')
            self.assertTrue(all(cell.get('id') for cell in notebook['cells']),
                            'every cell needs a stable id at nbformat minor 5')

    def test_environment_evidence_excludes_venv_and_preserves_failure(self):
        assignment = next(node for node in ast.walk(ast.parse(CODE))
                          if isinstance(node, ast.Assign)
                          and any(isinstance(t, ast.Name) and t.id == 'evidence_code' for t in node.targets))
        code = ast.literal_eval(assignment.value)
        parent = Path(__file__).resolve().parents[2] / '.runtime/b1_objective017_deployment'
        with tempfile.TemporaryDirectory(dir=parent) as temp:
            root = Path(temp); runtime = root / 'runtime'; runtime.mkdir()
            (runtime / 'FAILED.json').write_text('{"error_type":"TimeoutError"}')
            (runtime / 'INSTALL.log').write_text('installation evidence')
            (runtime / 'venv').mkdir()
            (runtime / 'venv' / 'large.bin').write_bytes(b'not a receipt')
            result = subprocess.run([sys.executable, '-B', '-c', code, str(runtime), str(root/'evidence')],
                                    capture_output=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr.decode())
            inventory = json.loads((root/'evidence/INVENTORY.json').read_bytes())
            self.assertEqual(set(inventory), {'FAILED.json', 'INSTALL.log'})
            self.assertFalse((root/'evidence/venv').exists())


if __name__ == '__main__':
    unittest.main()
