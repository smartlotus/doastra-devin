"""CPU source/admission tests; no providers, models or native calls."""
import ast
import importlib.util
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

from . import build, launch
from ..launch006_queue_compat import launch as queue

def revision():
    path=build.HERE/'source/continuation008.py'
    spec=importlib.util.spec_from_file_location('mx_test008',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

class IntegrationTests(unittest.TestCase):
    def test_binding_installs_exact_function_and_restores_on_failure(self):
        from research.act_time_mix_20261021.formal_v1 import prefix
        module=revision();original=prefix.run
        with self.assertRaisesRegex(RuntimeError,'injected'):
            with module.prefix_binding():
                self.assertIsNot(prefix.run,original)
                self.assertEqual(prefix.run.__code__.co_filename,str(build.HERE/'source/prefix_prospective.py'))
                self.assertIs(prefix.run.__globals__['Ledger'],original.__globals__['Ledger'])
                self.assertEqual(prefix.run.__globals__['PREFIX_CAPS'],original.__globals__['PREFIX_CAPS'])
                raise RuntimeError('injected')
        self.assertIs(prefix.run,original)
        with patch.object(module,'NEW_PREFIX','0'*64):
            with self.assertRaises(ValueError):
                with module.prefix_binding():self.fail('drift admitted')
        self.assertIs(prefix.run,original)

    def test_worker_binding_and_policy(self):
        module=revision();calls=[]
        from research.act_time_mix_20261021.formal_v1 import prefix
        original=prefix.run
        def worker(*args):
            self.assertIsNot(prefix.run,original);calls.append(args);return 'stub-only'
        with patch.object(module,'validate_revision'),patch.object(module.original,'worker',worker):
            self.assertEqual(module.worker('cfg','sha'),'stub-only')
        self.assertEqual(calls,[('cfg','sha')]);self.assertIs(prefix.run,original)
        self.assertEqual([module.POLICY[k] for k in ('wall_seconds','publication_seconds','stop_grace_seconds','scientific_updates','scientific_episodes')],[2400,600,600,500,24])
        self.assertEqual(module.POLICY['prior_consumed'],dict(controls=49,physics=2450,renders=6,updates=0,episodes=0))

    def test_packet_and_job_chain(self):
        source=build.HERE/'source';manifest=json.loads((source/'SOURCE_PACKET.json').read_text())
        for name,row in manifest['files'].items():
            self.assertEqual(build.sha(source/name),row['sha256'])
            self.assertEqual((source/name).stat().st_size,row['bytes'])
        module=revision();self.assertEqual(module.PREVIOUS,build.sha(source/'continuation002.py'))
        job=(source/'job.py').read_text()
        old=(build.BASE/'launch004/job.py').read_text()
        self.assertEqual(job.replace(build.sha(source/'continuation008.py'),build.OLD_REVISION),old)
        for name in ('entry_window','submit_window','submit','notebook'):
            def tree(path):
                return ast.dump(next(n for n in ast.parse(Path(path).read_text()).body if isinstance(n,ast.FunctionDef) and n.name==name))
            self.assertEqual(tree(launch.__file__),tree(queue.__file__))

    def test_continuation_stages_both_sources_and_routes_new_supervisor(self):
        module=revision();calls=[]
        with tempfile.TemporaryDirectory(dir=build.HERE) as temporary:
            root=Path(temporary);preparation=root/'preparation';package=preparation/'package';package.mkdir(parents=True)
            runtime=root/'RUNTIME.json';runtime.write_text(json.dumps({'original':'preserved'}))
            settings=root/'SETTINGS.json';settings.write_text(json.dumps(dict(preparation=str(preparation),
                operational_revision=dict(module.POLICY,source_sha256=build.sha(module.__file__)))))
            def configure(*args):return dict(runtime_config=str(runtime),runtime_sha256=build.sha(runtime))
            process=types.SimpleNamespace(run=lambda argv,**kwargs:calls.append(argv))
            previous=types.SimpleNamespace(subprocess=process)
            def resume(*args):
                result=module.packet.configure('fixture')
                previous.subprocess.run(['python','-B','-m','research.mx_kaggle_20261026.private_exchange001.runtime','supervise'])
                return result
            previous.resume=resume
            loader=types.SimpleNamespace(exec_module=lambda unused:None)
            spec=types.SimpleNamespace(loader=loader)
            with patch.object(module.packet,'configure',configure),patch.object(module.importlib.util,'spec_from_file_location',return_value=spec),patch.object(module.importlib.util,'module_from_spec',return_value=previous):
                result=module.continue_prepared(build.HERE/'source/continuation002.py','a','b','c',settings,build.sha(settings))
                self.assertIs(module.packet.configure,configure)
                self.assertIs(previous.subprocess,process)
            target=package/Path(module.PACKAGE.replace('.','/'))/'runtime.py'
            self.assertEqual(build.sha(target),build.sha(module.__file__))
            self.assertEqual(build.sha(target.with_name('prefix_prospective.py')),build.NEW_PREFIX)
            self.assertEqual(json.loads(Path(result['runtime_config']).read_text())['original'],'preserved')
            self.assertEqual(calls[0][3],module.PACKAGE+'.runtime')

    def test_freeze_new_source_only(self):
        source=build.HERE/'source';manifest=json.loads((source/'SOURCE_PACKET.json').read_text())
        cfg=json.loads((build.BASE/'launch005/SETTINGS_TEMPLATE.json').read_text())
        cfg.update(kernel_ref='lotus30/mx-original500-24-launch008',nonce='offline-test-only',
            bootstrap_path='/kaggle/input/datasets/lotus30/fake-grant/access.json',bootstrap_sha256='a'*64,
            private_input_receipt=dict(private=True,version=1,full_byte_readback_verified=True,sha256='a'*64,
                ref='lotus30/fake-grant',expires_at_epoch=14000),
            source_input_receipt=dict(private=True,version=1,full_byte_readback_verified=True,
                ref='lotus30/fake-source008',files=manifest['files']))
        with tempfile.TemporaryDirectory(dir=build.HERE) as temporary:
            root=Path(temporary);settings=root/'SETTINGS.json'
            settings.write_text(json.dumps(cfg))
            with patch.object(launch.time,'time',return_value=10000):
                receipt=launch.freeze(settings,launch.sha(settings),root/'frozen')
            frozen=launch.read(root/'frozen/CONFIG.json')
            self.assertEqual(frozen['revision_entry'],'/kaggle/input/datasets/lotus30/fake-source008/continuation008.py')
            self.assertEqual(frozen['not_after_epoch'],15700)
            self.assertEqual(receipt['job_sha256'],build.sha(source/'job.py'))
            cfg['source_input_receipt']['files']['prefix_prospective.py']['sha256']='0'*64
            settings.write_text(json.dumps(cfg))
            with patch.object(launch.time,'time',return_value=10000),self.assertRaisesRegex(ValueError,'source packet008'):
                launch.freeze(settings,launch.sha(settings),root/'bad')
            self.assertFalse((root/'bad').exists())

if __name__=='__main__':unittest.main()
