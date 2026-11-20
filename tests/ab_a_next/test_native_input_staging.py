"""Integration of the actual frozen stage functions with source-bound selection."""
import ast
import base64
import hashlib
import io
import json
import lzma
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest

from research.ab_a_next.build_native_input_staging import build

TASK=Path(__file__).resolve().parents[2]


def original():
    nb=json.loads((TASK/'plans/20261112_ab_a_next/native_qualification_002/notebook.ipynb').read_bytes())
    values=[]
    for cell in nb['cells']:
        if cell['cell_type']!='code':continue
        for node in ast.walk(ast.parse(''.join(cell['source']))):
            if isinstance(node,ast.Assign) and any(isinstance(n,ast.Name) and n.id=='bundle' for n in node.targets):values.append(node.value.args[0].value)
    value,=values;return base64.b64decode(json.loads(lzma.decompress(base64.b64decode(value)))['a02_interface_cloud.py'])


def pin(body):return dict(bytes=len(body),sha256=hashlib.sha256(body).hexdigest())


class StagingIntegrationTests(unittest.TestCase):
    def staging(self):
        sys.path.insert(0,str(TASK/'research/ab_a_next'));self.addCleanup(lambda:sys.path.remove(str(TASK/'research/ab_a_next')))
        scope=dict(__name__='synthetic_staging_integration');exec(compile(build(original()),'native_input_staging_fixture','exec'),scope)
        return scope

    def fixture(self,root):
        inputs=root/'input';teacher=inputs/'teacher';teacher.mkdir(parents=True)
        processors={n:('processor-'+n).encode() for n in ['config.json','pre.json','post.json','pre.safetensors','post.safetensors']}
        for name,body in processors.items():(teacher/name).write_bytes(body)
        manifest=teacher/'AB_A_INPUT_MANIFEST.json';manifest.write_text(json.dumps(dict(files=[dict(path=n,**pin(b)) for n,b in processors.items()])))
        payload={'encoder.safetensors':b'encoder-fixture','one.json':b'{}','two.json':b'{}','three.json':b'{}'}
        archive=inputs/'parity.tar.gz'
        with tarfile.open(archive,'w:gz') as stream:
            for n,b in payload.items():
                info=tarfile.TarInfo(n);info.size=len(b);stream.addfile(info,io.BytesIO(b))
        preferred=inputs/'datasets/lotus30/doastra-ab-a-fte-heads-20261110-001';preferred.mkdir(parents=True)
        other=inputs/'notebooks/lotus30/old-pair/inputs/heads';other.mkdir(parents=True)
        names=['features.json']+[f'{prefix}_{seed}.{suffix}' for seed in (6101,6102) for prefix,suffix in [('head','safetensors'),('head_config','json'),('action_stats','json')]]
        heads={n:('head-fixture-'+n).encode() for n in names}
        hmanifest=json.dumps(dict(files={n:pin(b) for n,b in heads.items()},teacher=dict(sha256='a'*64))).encode()
        for directory in (preferred,other):
            (directory/'AB_A_FTE_MANIFEST.json').write_bytes(hmanifest)
            for n,b in heads.items():(directory/n).write_bytes(b)
        spec=dict(processor_pins=dict({n:pin(b) for n,b in processors.items()},**{'encoder.safetensors':pin(payload['encoder.safetensors'])}),
            input_archive=dict(name=archive.name,**pin(archive.read_bytes()),files=[dict(name=n,**pin(b)) for n,b in payload.items()]),
            heads_manifest=pin(hmanifest),head_pins={n:pin(b) for n,b in heads.items()},runtime=dict(teacher_sha256='a'*64),
            input_source_contexts=dict(heads=dict(ref='lotus30/doastra-ab-a-fte-heads-20261110-001/1',kind='dataset')))
        return inputs,manifest,preferred,other,spec

    def test_real_stage_derivative_ignores_unbound_alias_and_copies_all_pins(self):
        stage=self.staging()
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);inputs,manifest,preferred,other,spec=self.fixture(root);evidence=root/'evidence';evidence.mkdir()
            (other/'head_6101.safetensors').write_bytes(b'corrupt-unbound-copy')
            processors,heads=stage['stage_inputs'](spec,inputs,evidence,manifest)
            self.assertEqual(len(list(processors.iterdir())),6);self.assertEqual(len(list(heads.iterdir())),8)
            proof=json.loads((evidence/'HEADS_SOURCE_RESOLUTION.json').read_bytes())
            self.assertEqual(proof['existing_mount'],str(preferred.resolve()))
            self.assertEqual(proof['resolution']['complete_aliases'],1)

    def test_missing_preferred_payload_never_falls_back_to_other_complete_copy(self):
        stage=self.staging()
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);inputs,manifest,preferred,other,spec=self.fixture(root);evidence=root/'evidence';evidence.mkdir()
            (preferred/'head_6101.safetensors').unlink()
            with self.assertRaises(ValueError):stage['stage_inputs'](spec,inputs,evidence,manifest)
            proof=json.loads((evidence/'HEADS_SOURCE_RESOLUTION.json').read_bytes())
            self.assertEqual(proof['resolution']['candidates'][0]['status'],'PAYLOAD_REJECTED')

    def test_derivative_requires_exact_frozen_source(self):
        with self.assertRaises(ValueError):build(original()+b'\n')


if __name__=='__main__':unittest.main()
