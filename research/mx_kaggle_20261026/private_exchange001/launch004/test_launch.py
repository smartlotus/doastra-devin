import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from . import job,launch,host_hook


class Wiring(unittest.TestCase):
    def setUp(self):
        root=launch.ROOT/'reports/mx_kaggle_20261026/private_exchange001/launch004/fixtures'
        root.mkdir(parents=True,exist_ok=True)
        self.home=Path(tempfile.mkdtemp(prefix='isolated_',dir=root))

    def test_real_after_setup_order_binds_updated_slot(self):
        cfg=dict(home=str(self.home),revision_entry='revision',continuation_entry='previous',logical_base='/mx/fixture',
            settings_template={'job_profile':{'storage':{}}})
        config=self.home/'config.json';job.write(config,cfg)
        job.write(self.home/'ADMISSION.json',dict(preparation=str(self.home/'preparation'),boot_id='actual-boot',endpoint='exact-owned'))
        control=self.home/'preparation_continuation';control.mkdir()
        job.write(control/'ACCEPTED_PREPARATION.json',{'fixture':'accepted'})
        active=self.home/'active-fixture.json';active.write_text('synthetic-noncredential')
        events=[]
        def refresh(*args):events.append('postsetup-original-exchange');return active
        def compile_settings(template,digest,output):
            events.append('compile');value=job.read(template)
            self.assertEqual(value['bootstrap_sha256'],job.sha(active))
            self.assertEqual(value['bootstrap_path'],str(active))
            job.write(output,value);return {'settings_sha256':job.sha(output)}
        def continuation(*args):
            events.append('continue-exact-preparation')
            self.assertEqual(args[4],self.home/'SETTINGS_OPERATIONAL003.json')
            return {'status':'FIXTURE_ORIGINAL_RETURN'}
        module=SimpleNamespace(compile_settings=compile_settings,continue_prepared=continuation)
        with patch.object(job,'refresh_after_setup',side_effect=refresh),patch.object(job,'load',return_value=module):
            result=job.after_setup(config)
        self.assertEqual(events,['postsetup-original-exchange','compile','continue-exact-preparation'])
        self.assertEqual(result['status'],'FIXTURE_ORIGINAL_RETURN')

    def test_bootstrap_lifetime_rejects_before_setup_or_secret_read(self):
        cfg=dict(total_seconds=4800,not_after_epoch=time.time()+4800,bootstrap_expires_at_epoch=time.time()+100)
        with patch.object(job,'stage_source') as stage:
            with self.assertRaisesRegex(TimeoutError,'survive bounded setup'):job.bootstrap(cfg)
            stage.assert_not_called()

    def test_catalog_uses_actual_completed_data_evidence(self):
        result=launch.catalog()
        self.assertIn('lotus30/doastra-mx-original-training-data-20261025-v1/1',result['dataset_refs'])
        self.assertEqual(set(result['mounts']),{'training_tree','native_archive','data_archive','descriptor','checkpoint','backbone'})
        self.assertTrue(result['mounts']['data_archive'].endswith('dataset.tar.bin'))

    def test_notebook_is_valid_and_has_only_sanitized_output(self):
        cfg={'job_path':'/kaggle/input/private/job.py','job_sha256':'a'*64,'not_after_epoch':1}
        result=launch.notebook(cfg);source=''.join(result['cells'][0]['source'])
        compile(source,'fixture','exec')
        self.assertIn('MX_LAUNCH004.json',source)
        self.assertNotIn('access_token',source)
        self.assertNotIn('refresh_token',source)
        with self.assertRaisesRegex(ValueError,'Credential body'):
            launch.notebook(dict(cfg,nested={'refresh_token':'synthetic-forbidden'}))

    def test_full_offline_freeze_connects_source_and_indexed_inputs(self):
        cfg=launch.read(Path(launch.__file__).parent/'SETTINGS_TEMPLATE.json')
        names={'packet010.tar.bin':job.PACKET_SHA,'continuation002.py':job.CONTINUATION,
            'continuation003.py':job.REVISION,'job.py':launch.sha(Path(launch.__file__).parent/'job.py')}
        cfg.update(kernel_ref='lotus30/isolated-fixture-not-submit',nonce='fixture',logical_base='/mx/fixture',
            provider_cap_verified=True,provider_cap_seconds=4800,bootstrap_sha256='a'*64,
            bootstrap_path='/kaggle/input/datasets/lotus30/fixture-private/access.json',
            private_input_receipt=dict(private=True,version=1,full_byte_readback_verified=True,
                ref='lotus30/fixture-private',sha256='a'*64,expires_at_epoch=time.time()+3600),
            source_input_receipt=dict(private=True,version=1,full_byte_readback_verified=True,
                ref='lotus30/fixture-source',files={n:{'sha256':h} for n,h in names.items()}))
        source=self.home/'settings.json';launch.write(source,cfg)
        result=launch.freeze(source,launch.sha(source),self.home/'frozen')
        self.assertEqual(result['provider_calls'],0)
        frozen=launch.read(self.home/'frozen/CONFIG.json')
        self.assertEqual(len(frozen['dataset_refs']),7)
        self.assertEqual(frozen['bootstrap_expires_at_epoch'],cfg['private_input_receipt']['expires_at_epoch'])
        self.assertEqual(frozen['mounts']['checkpoint'].split('/')[-1],'g_005000_ec3a114e548d4c44b53844b2cd0af732.pt')

    def test_host_hook_connects_same_actual_boot_then_original_session(self):
        cfg={'nonce':'fixture-nonce','kernel_ref':'lotus30/fixture','logical_base':'/mx/fixture','not_after_epoch':999}
        launch_config=self.home/'launch.json';host_config=self.home/'host.json'
        job.write(launch_config,cfg);job.write(host_config,{'host_private':'unused-fixture'})
        fake=SimpleNamespace(observe_line=lambda line:'ORIGINAL_EVENT',tick=lambda rid:'ORIGINAL_TICK')
        hook=host_hook.Hook(self.home,launch_config,job.sha(launch_config),host_config,job.sha(host_config),self.home/'bound.json')
        with patch.object(host_hook,'HostSession',return_value=fake) as session:
            marker=dict(mx_boot=dict(nonce='fixture-nonce',endpoint='lotus30/fixture@fixture-nonce',
                provider_deadline_epoch=999,boot_id='actual-boot'))
            self.assertEqual(hook.observe_verified_line(json.dumps(marker)),'HOST_BOUND_TO_ACTUAL_BOOT')
            session.assert_called_once()
            self.assertEqual(hook.observe_verified_line('{"mx_boundary_request_id":"initial_POSTSETUP_0001"}'),'ORIGINAL_EVENT')
            self.assertEqual(hook.tick('initial_POSTSETUP_0001'),'ORIGINAL_TICK')
            marker['mx_boot']['boot_id']='foreign'
            with self.assertRaisesRegex(ValueError,'Changed boot'):hook.observe_verified_line(json.dumps(marker))


if __name__=='__main__':unittest.main()
