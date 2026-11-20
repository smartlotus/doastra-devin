import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import environment as env


class EnvironmentTests(unittest.TestCase):
    def test_mx_accepts_cp313_patch_difference_but_not_wrong_abi(self):
        with patch.object(env.sys, 'platform', 'linux'), patch.object(env.ctypes.util, 'find_library', return_value='libOSMesa.so'), patch.object(env.sys, 'version', '3.13.15'):
            with patch.object(env.sys, 'version_info', (3, 13, 15)):
                env.require_runtime()
            with patch.object(env.sys, 'version_info', (3, 12, 9)):
                with self.assertRaises(ValueError):
                    env.require_runtime()

    def test_missing_osmesa_refuses_before_installation(self):
        with patch.object(env.sys, 'platform', 'linux'), patch.object(env.sys, 'version_info', (3, 13, 15)), patch.object(env.ctypes.util, 'find_library', return_value=None):
            with self.assertRaises(ValueError):
                env.require_runtime()

    def test_mount_copy_retains_corrupt_partial_and_never_overwrites(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)/'source';target=Path(directory)/'target'
            source.write_bytes(b'abc')
            with self.assertRaises(ValueError):
                env.copy_archive(source, target, dict(bytes=3, sha256='0'*64))
            self.assertEqual(target.read_bytes(), b'abc')
            with self.assertRaises(FileExistsError):
                env.copy_archive(source, target, dict(bytes=3, sha256=env.sha(source)))

    def test_manifest_omission_or_rebinding_rejected_before_using_inventory(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);plan=root/'MX_ENVIRONMENT.json'
            original={'files':{'source.py':{'sha256':'a'*64,'bytes':1}}}
            plan.write_text(json.dumps(original));expected=env.sha(plan)
            for changed in ({'files':{}},{'files':{'source.py':{'sha256':'b'*64,'bytes':1}}}):
                plan.write_text(json.dumps(changed))
                with self.assertRaisesRegex(ValueError,'Caller-frozen'):
                    env.verify_packet(root,expected)

    def fixture(self, root):
        native_lock=b'mujoco==3.3.7 --hash=sha256:abc\nfsspec==2026.9.0 --hash=sha256:def\n'
        manifest=json.dumps({'assets':[dict(path='requirements.lock', bytes=len(native_lock), sha256=hashlib.sha256(native_lock).hexdigest())]}).encode()
        paths={};refs={}
        for name,files in {'training':{'linux_requirements.lock':b'fsspec==2026.2.0 --hash=sha256:123\n'},'native':{'requirements.lock':native_lock,'manifest.json':manifest}}.items():
            path=root/(name+'.tar')
            with tarfile.open(path,'x') as tar:
                for n,b in files.items():
                    info=tarfile.TarInfo(n);info.size=len(b);tar.addfile(info,io.BytesIO(b))
            paths[name]=path;refs[name]=dict(bytes=path.stat().st_size,sha256=env.sha(path))
        metadata=dict(python='historical Python retained', versions={'mujoco':'3.3.7'},mujoco_library_sha256='a'*64)
        return paths,refs,(metadata,dict(manifest_sha256=hashlib.sha256(manifest).hexdigest()))

    def run_fixture(self, root, command, stop=lambda:None):
        paths,refs,metadata=self.fixture(root)
        with patch.object(env,'ARCHIVES',refs), patch.object(env,'verify_packet',return_value=metadata), patch.object(env,'require_runtime'), patch.object(env.shutil,'disk_usage',return_value=SimpleNamespace(free=10**12)):
            return env.restore(root,root,paths['training'],paths['native'],expected_plan_sha='f'*64,command=command,stop=stop)

    def test_two_real_archives_stage_one_environment_without_changing_original_locks(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);calls=[]
            def command(argv,log,child_env):
                calls.append((argv,child_env));return 0
            result=self.run_fixture(root,command)
            target=root/'joint_environment'
            self.assertIn('fsspec==2026.9.0',(target/'native/requirements.lock').read_text())
            self.assertNotIn('fsspec', (target/'native_compatible.lock').read_text())
            self.assertIn('fsspec==2026.2.0',(target/'training/linux_requirements.lock').read_text())
            installs=[a for a,_ in calls if 'install' in a]
            self.assertEqual(len(installs),2)
            for a in installs:
                self.assertIn('--no-index',a);self.assertIn('--require-hashes',a)
            self.assertIn('--no-deps',installs[1])
            self.assertTrue(all(e['MUJOCO_GL']==e['PYOPENGL_PLATFORM']=='osmesa' for _,e in calls))
            self.assertEqual(result['source_python'],'historical Python retained')
            self.assertFalse(result['formal_execution_admitted'])
            self.assertEqual(result['optimizer_updates'],0)
            self.assertTrue((target/'RESTORED.json').exists())

    def test_command_failure_and_stop_cannot_publish_success(self):
        for mode in ('bad_exit','unknown_exit','stop'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                root=Path(directory);calls=[]
                def command(argv,log,child_env):
                    calls.append(argv)
                    return 1 if mode=='bad_exit' else None if mode=='unknown_exit' else 0
                def stop():
                    if mode=='stop' and calls:raise RuntimeError('STOP')
                with self.assertRaises(RuntimeError):self.run_fixture(root,command,stop)
                self.assertFalse((root/'joint_environment/RESTORED.json').exists())
                self.assertTrue((root/'joint_environment/FAILED.json').exists())

    def test_native_library_and_package_versions_checked_without_exact_python_string(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);library=root/'libmujoco.so.3.3.7';library.write_bytes(b'actual library fixture')
            metadata=dict(python='source 3.13.16',versions={'mujoco':'3.3.7'},mujoco_library_sha256=env.sha(library))
            code=env.check_source(metadata)
            versions=dict(metadata['versions'],torch='2.10.0+cu128',torchvision='0.25.0+cu128',lerobot='0.4.4',fsspec='2026.2.0')
            with patch.dict('sys.modules',mujoco=SimpleNamespace(__file__=str(root/'__init__.py'))), patch.object(env.sys,'platform','linux'),patch.object(env.sys,'version_info',(3,13,15)),patch('importlib.metadata.version',side_effect=versions.__getitem__),patch('builtins.print'):
                exec(compile(code,'probe','exec'),{})
                library.write_bytes(b'different')
                with self.assertRaises(AssertionError):exec(compile(code,'probe','exec'),{})


if __name__=='__main__':unittest.main()
