import tempfile
import unittest
from pathlib import Path
from . import exact_runtime_integration as integration


class IntegrationTests(unittest.TestCase):
    def test_host_discovery_removed_and_scientific_settings_retained(self):
        result=integration.clean_environment('/isolated/runtime','/frozen/source',{
            'PYTHONPATH':'/host/injected','PYTHONHOME':'/host','PYTHONSTARTUP':'/host/start.py',
            'LD_PRELOAD':'/host/inject.so','LD_LIBRARY_PATH':'/host/lib',
            'CUBLAS_WORKSPACE_CONFIG':':4096:8','MUJOCO_GL':'osmesa'})
        self.assertNotIn('PYTHONHOME',result)
        self.assertNotIn('PYTHONSTARTUP',result)
        self.assertNotIn('LD_PRELOAD',result)
        self.assertEqual(result['PYTHONNOUSERSITE'],'1')
        self.assertEqual(result['PYTHONSAFEPATH'],'1')
        self.assertEqual(result['CUBLAS_WORKSPACE_CONFIG'],':4096:8')
        self.assertEqual(result['MUJOCO_GL'],'osmesa')
        self.assertNotIn('/host',result['PYTHONPATH'])

    def test_target_abi_accepts_original_tags(self):
        for tag in ('cp313-cp313-manylinux_2_28_x86_64','cp39-abi3-manylinux_2_28_x86_64',
                    'py313-none-any','py3-none-any','cp313-cp313-linux_x86_64'):
            self.assertTrue(integration.compatible_tag(tag),tag)

    def test_target_abi_rejects_newer_or_wrong_arch(self):
        for tag in ('cp314-cp314-manylinux_2_28_x86_64','cp313-cp313-manylinux_2_40_x86_64',
                    'cp313-cp313-manylinux_2_28_aarch64','cp313-cp313-win_amd64'):
            self.assertFalse(integration.compatible_tag(tag),tag)

    def test_frozen_source_change_is_not_relabelled(self):
        root=Path(__file__).resolve().parents[2]/'.runtime/act_eval_suffix_kaggle_20261026'
        with tempfile.TemporaryDirectory(dir=root) as directory:
            directory=Path(directory);source=directory/'worker.py';source.write_text('x=1\n')
            integration.save(directory/'CONFIG.json',{'source_sha256':{'worker.py':integration.sha(source)}})
            self.assertEqual(len(integration.audit_sources(directory)),1)
            source.write_text('x=2\n')
            with self.assertRaises(ValueError):integration.audit_sources(directory)


if __name__=='__main__':unittest.main()
