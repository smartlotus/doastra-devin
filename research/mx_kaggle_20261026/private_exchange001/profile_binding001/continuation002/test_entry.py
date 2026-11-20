import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch, Mock
from contextlib import ExitStack
from . import entry

ROOT=Path(__file__).resolve().parents[5]
REAL_ADMISSION=entry.admission


class Continuation(unittest.TestCase):
    def setUp(self):
        home=ROOT/'reports/mx_kaggle_20261026/private_exchange001/profile_binding001/continuation002/fixtures'
        home.mkdir(parents=True,exist_ok=True)
        self.work=Path(tempfile.mkdtemp(prefix='isolated_',dir=home))
        self.cfg=dict(source=str(self.work/'source'),control=str(self.work/'control'),
            preparation=str(self.work/'preparation'),mounts=str(self.work/'mounts.json'),
            boot_id='fixture-boot',endpoint='fixture-owned',owner_nonce='fixture-owner',
            preparation_seconds=30,provider_deadline_epoch=time.time()+1000)
        self.refs={'fixture':'a'*64}
        self.stack=ExitStack();self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(entry,'admission',return_value=self.cfg))
        self.stack.enter_context(patch.object(entry,'boot',return_value='fixture-boot'))
        self.stack.enter_context(patch.object(entry,'exact_prepared',return_value=self.refs))
        self.prepare=self.stack.enter_context(patch.object(entry.original,'prepare_observed',return_value={'status':'MX_CLOUD_INPUTS_PREPARED'}))

    def accepted(self):
        return entry.setup('fixture-admission','a'*64)['receipt_sha256']

    def settings(self):
        value=entry.read(ROOT/'research/mx_kaggle_20261026/private_exchange001/SETTINGS_TEMPLATE.json')
        value.update(preparation=self.cfg['preparation'],endpoint=self.cfg['endpoint'],boot_id=self.cfg['boot_id'],
            overlay_manifest_sha256=entry.MANIFEST,wall_seconds=100,
            control=str(self.work/'science_control'),run_root=str(self.work/'run'),
            configuration_directory=str(self.work/'config'),access_path=str(self.work/'access.json'),
            public_result=str(self.work/'final.json'))
        path=self.work/'settings.json';path.write_text(json.dumps(value))
        return path,entry.sha(path)

    def test_setup_has_no_science_profile_or_credential_dependency(self):
        with patch.object(entry.original,'stage_access') as access,patch.object(entry.original,'validate_settings') as validate:
            self.accepted();self.prepare.assert_called_once();access.assert_not_called();validate.assert_not_called()

    def test_existing_preparation_is_never_adopted(self):
        Path(self.cfg['preparation']).mkdir()
        with self.assertRaises(FileExistsError):self.accepted()
        self.prepare.assert_not_called()

    def test_mismatched_runtime_rejected_before_science(self):
        receipt=self.accepted();self.cfg['endpoint']='foreign'
        with self.assertRaisesRegex(ValueError,'runtime/preparation changed'):
            entry.resume('fixture-admission','a'*64,receipt,'missing','missing')

    def test_original_profile_gate_before_credential_or_model(self):
        receipt=self.accepted();path,digest=self.settings()
        with patch.object(entry.original,'stage_access') as access,patch.object(entry.packet,'stage') as stage:
            with self.assertRaisesRegex(ValueError,'finite runtime settings'):
                entry.resume('fixture-admission','a'*64,receipt,path,digest)
            access.assert_not_called();stage.assert_not_called()
        self.assertFalse((Path(self.cfg['control'])/'SCIENCE_CONTINUATION_INTENT.json').exists())

    def test_exact_continuation_never_repeats_setup_and_single_consumption(self):
        receipt=self.accepted();path,digest=self.settings();value=entry.read(path)
        value['job_profile']['next_unit_validity_seconds']['initial']=120
        value['job_profile']['save_reserve_seconds']=30
        path.write_text(json.dumps(value));digest=entry.sha(path)
        runtime_config=self.work/'runtime.json'
        runtime_config.write_text(json.dumps({'job_config':'fixture-job','job_config_sha256':'b'*64}))
        Path(value['public_result']).write_text(json.dumps({'status':'FIXTURE_NO_SCIENCE'}))
        with patch.object(entry.original,'validate_settings') as gate,patch.object(entry.packet,'stage') as stage,\
            patch.object(entry.packet,'configure',return_value={'runtime_config':str(runtime_config),'runtime_sha256':'c'*64}),\
            patch.object(entry.runtime,'validate') as runtime_gate,patch.object(entry.scientific_entry,'command') as scientific_gate,\
            patch.object(entry.original,'stage_access') as access,patch.object(entry.subprocess,'run',return_value=Mock(returncode=0)) as run:
            result=entry.resume('fixture-admission','a'*64,receipt,path,digest)
            self.assertEqual(result['status'],'FIXTURE_NO_SCIENCE')
            self.prepare.assert_called_once();gate.assert_called_once();runtime_gate.assert_called_once()
            scientific_gate.assert_called_once();access.assert_called_once();run.assert_called_once();stage.assert_called_once()
            with self.assertRaises(FileExistsError):entry.resume('fixture-admission','a'*64,receipt,path,digest)
            run.assert_called_once()

    def test_receipt_hash_and_mutation_rejected(self):
        receipt=self.accepted()
        with self.assertRaisesRegex(ValueError,'exact accepted'):
            entry.resume('fixture-admission','a'*64,'0'*64,'missing','missing')
        self.refs['fixture']='changed'
        with self.assertRaisesRegex(ValueError,'runtime/preparation changed'):
            entry.resume('fixture-admission','a'*64,receipt,'missing','missing')

    def test_real_admission_checks_packet_sources_and_current_boot(self):
        cfg=dict(self.cfg,schema='mx.preparation-continuation002',entry_sha256=entry.sha(entry.__file__),
            manifest_sha256=entry.MANIFEST,
            source=str(ROOT/'reports/mx_kaggle_20261026/private_exchange001/packet010/cold'))
        Path(cfg['mounts']).write_text('{}');cfg['mounts_sha256']=entry.sha(cfg['mounts'])
        path=self.work/'admission.json';path.write_text(json.dumps(cfg))
        with patch.object(entry,'private_path'):
            self.assertEqual(REAL_ADMISSION(path,entry.sha(path))['endpoint'],'fixture-owned')
            cfg['boot_id']='foreign';path.write_text(json.dumps(cfg))
            with self.assertRaisesRegex(ValueError,'runtime identity'):
                REAL_ADMISSION(path,entry.sha(path))


if __name__=='__main__':unittest.main()
