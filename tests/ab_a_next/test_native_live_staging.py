"""Exercise the exact frozen successor stager with duplicate cloud input aliases."""

import ast
import base64
import hashlib
import json
import lzma
from pathlib import Path
import runpy
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
FIXTURE=runpy.run_path(str(ROOT/'tests/ab_a_next/test_native_input_staging.py'))['StagingIntegrationTests']().fixture


class FrozenNativeLiveStagingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        plan=ROOT/'plans/20261112_ab_a_next/native_live_002'
        cls.spec=json.loads((plan/'SPEC.json').read_bytes())
        code=''.join(json.loads((plan/'notebook.ipynb').read_bytes())['cells'][0]['source'])
        for node in ast.walk(ast.parse(code)):
            if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='bundle' for t in node.targets):
                packed=base64.b64decode(ast.literal_eval(node.value.args[0]))
                assert hashlib.sha256(packed).hexdigest()==cls.spec['source_bundle']['sha256']
                cls.modules={name:base64.b64decode(value) for name,value in json.loads(lzma.decompress(packed)).items()}

    def stage(self):
        resolver=types.ModuleType('native_manifest_resolver')
        with patch.dict(sys.modules,{'native_manifest_resolver':resolver}):
            exec(compile(self.modules['native_manifest_resolver.py'],'frozen_resolver','exec'),resolver.__dict__)
            namespace=dict(__name__='frozen_native_staging')
            exec(compile(self.modules['native_input_staging.py'],'frozen_stager','exec'),namespace)
        return namespace['stage_inputs']

    def test_frozen_runner_selects_the_previously_qualified_source_and_context(self):
        original=json.loads((ROOT/'plans/20261112_ab_a_next/native_qualification_003/SPEC.json').read_bytes())
        self.assertEqual(self.spec['input_source_contexts'],original['input_source_contexts'])
        self.assertEqual(self.spec['input_staging_qualification'],original['input_staging_qualification'])
        self.assertEqual(hashlib.sha256(self.modules['native_input_staging.py']).hexdigest(),
                         original['input_staging_qualification']['derivative_sha256'])
        imports=[node for node in ast.walk(ast.parse(self.modules['native_live_cloud.py']))
                 if isinstance(node,ast.ImportFrom) and any(item.name=='stage_inputs' for item in node.names)]
        self.assertEqual([node.module for node in imports],['native_input_staging'])
        for name in ('native_live_cloud.py','native_live_worker.py'):
            self.assertEqual(hashlib.sha256(self.modules[name]).hexdigest(),
                             self.spec['modules'][name])

    def test_exact_frozen_stager_handles_two_matching_manifests_without_using_unbound_payload(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.ops/local') as directory:
            inputs,manifest,preferred,other,spec=FIXTURE(Path(directory))
            self.assertEqual(len(list(inputs.rglob('AB_A_FTE_MANIFEST.json'))),2)
            (other/'head_6101.safetensors').write_bytes(b'bad-unbound-copy')
            evidence=Path(directory)/'evidence';evidence.mkdir()
            processors,heads=self.stage()(spec,inputs,evidence,manifest)
            self.assertEqual(len(list(processors.iterdir()))+len(list(heads.iterdir())),14)
            self.assertEqual((heads/'head_6101.safetensors').read_bytes(),
                             (preferred/'head_6101.safetensors').read_bytes())
            proof=json.loads((evidence/'HEADS_SOURCE_RESOLUTION.json').read_bytes())
            self.assertEqual(proof['existing_mount'],str(preferred.resolve()))

    def test_exact_frozen_stager_refuses_missing_bound_head_even_with_complete_other_alias(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.ops/local') as directory:
            inputs,manifest,preferred,other,spec=FIXTURE(Path(directory))
            (preferred/'head_6101.safetensors').unlink()
            evidence=Path(directory)/'evidence';evidence.mkdir()
            with self.assertRaises(ValueError):self.stage()(spec,inputs,evidence,manifest)
            self.assertFalse((evidence/'inputs/heads/head_6101.safetensors').exists())


if __name__=='__main__':unittest.main()
