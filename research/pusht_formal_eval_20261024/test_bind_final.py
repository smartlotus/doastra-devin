"""Metadata-derived expectations must match the actual cold archive consumer."""
import copy
import shutil
import json
from .test_models import ModelConsumerTests
from .bind_final import expected_bindings
from .restore_model import restore


class BindingTests(ModelConsumerTests):
    def expected(self, shared=None):
        return expected_bindings(self.root/'export','restored',shared or {
            k:self.bindings[k] for k in ('data_manifest','config','backbone')},self.training,'24_7101')

    def test_expectations_equal_actual_restore(self):
        expected=self.expected()
        actual=restore(self.root,'restored',self.root/'export/MODEL_MANIFEST.json',
            self.root/'export/CHECKPOINT_PROVIDER_REF.json',
            {k:self.bindings[k]['path'] for k in ('data_manifest','config','backbone')},
            self.training,'24_7101',lambda ref,path:shutil.copyfile(self.root/'export/final5000.tar',path))
        self.assertEqual(actual,expected)

    def test_metadata_mutation_refused(self):
        p=self.root/'export/TERMINAL.json';p.write_bytes(p.read_bytes()+b' ')
        with self.assertRaisesRegex(ValueError,'metadata bytes'):
            self.expected()

    def test_foreign_shared_config_refused(self):
        shared={k:copy.deepcopy(self.bindings[k]) for k in ('data_manifest','config','backbone')}
        shared['config']['sha256']='0'*64
        with self.assertRaisesRegex(ValueError,'Shared scientific'):
            self.expected(shared)

    def test_foreign_schema_refused_before_cloud_restore(self):
        p=self.root/'export/MODEL_MANIFEST.json'
        value=json.loads(p.read_bytes());value['schema']='foreign'
        p.write_text(json.dumps(value))
        with self.assertRaisesRegex(ValueError,'schemas required'):
            self.expected()
