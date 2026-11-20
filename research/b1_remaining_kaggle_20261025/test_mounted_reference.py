"""Mount refusal and source closure tests; no GPU or provider calls."""
import ast
import copy
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from research.pusht_formal_act_20261024.portable_unit.manifest import atomic,read,sha,digest
from .mounted_reference import resolve,run,ROLE,SCOPE
from .prepare_mounted_reference import prepare
from .prepare_unit import ROOT


class MountedReferenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(dir=ROOT/'.runtime');self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.mount=self.root/'input';self.mount.mkdir()
        (self.mount/'state.pt').write_bytes(b'fixture; never constructed or loaded as model')
        reference=dict(schema='b1.qualified-reference.v1',role=ROLE,scope=SCOPE,
            formal_predecessor=False,formal_updates=0,step=2,sampled_windows=8,
            target_runtime_revision_sha256='a'*64,capsule_sha256=sha(self.mount/'state.pt'),
            capsule_bytes=(self.mount/'state.pt').stat().st_size)
        atomic(self.mount/'B1_REFERENCE.json',reference)
        self.pin=dict(reference_sha256=sha(self.mount/'B1_REFERENCE.json'),
            capsule_sha256=reference['capsule_sha256'],capsule_bytes=reference['capsule_bytes'],
            target_runtime_revision_sha256='a'*64)

    def test_exact_mount_resolves_and_duplicate_is_rejected(self):
        value=resolve(self.root,self.pin)
        self.assertEqual(value['capsule'],str(self.mount/'state.pt'))
        duplicate=self.root/'duplicate';duplicate.mkdir()
        (duplicate/'B1_REFERENCE.json').write_bytes((self.mount/'B1_REFERENCE.json').read_bytes())
        with self.assertRaisesRegex(ValueError,'One exact'):resolve(self.root,self.pin)

    def test_same_size_corruption_and_wrong_runtime_are_rejected(self):
        wrong=dict(self.pin,target_runtime_revision_sha256='b'*64)
        with self.assertRaisesRegex(ValueError,'identity/bytes'):resolve(self.root,wrong)
        capsule=self.mount/'state.pt';capsule.write_bytes(b'x'*capsule.stat().st_size)
        with self.assertRaisesRegex(ValueError,'identity/bytes'):resolve(self.root,self.pin)

    def test_formal_predecessor_cannot_masquerade_as_reference(self):
        value=read(self.mount/'B1_REFERENCE.json');value['role']='ACCEPTED_B1_PREDECESSOR'
        atomic(self.mount/'B1_REFERENCE.json',value,replace=True)
        pin=dict(self.pin,reference_sha256=sha(self.mount/'B1_REFERENCE.json'))
        with self.assertRaisesRegex(ValueError,'identity/bytes'):resolve(self.root,pin)

    def test_mutated_mount_is_rejected_before_any_construction(self):
        resolved=resolve(self.root,self.pin);atomic(self.root/'resolved.json',resolved)
        (self.mount/'state.pt').write_bytes(b'changed')
        with patch('research.b1_remaining_kaggle_20261025.gpu_qualification.owner',
                   return_value=dict(pid=1,boot_id='CPU fixture',start_ticks=1)), \
             patch('research.b1_remaining_kaggle_20261025.segment_backend.Backend') as backend:
            with self.assertRaises(ValueError):run(self.root,self.root/'resolved.json',self.root/'result')
            backend.assert_not_called()
        self.assertEqual(read(self.root/'result/TERMINAL.json')['construction_attempts'],0)

    def save_boundary(self,stop,elapsed):
        from .gpu_qualification import FIELDS,SCOPE as ORIGINAL_SCOPE
        fields={k:'fixture fingerprint' for k in FIELDS}
        ref=read(self.mount/'B1_REFERENCE.json')
        ref.update(identity=digest(ORIGINAL_SCOPE),model=dict(id='qualification',dose=30,seed=886102),
            original_owner=dict(boot_id='old fixture VM'),runtime=dict(fixture=True),field_fingerprints=fields)
        atomic(self.mount/'B1_REFERENCE.json',ref,replace=True)
        pin=dict(self.pin,reference_sha256=sha(self.mount/'B1_REFERENCE.json'))
        atomic(self.root/'resolved.json',resolve(self.root,pin))
        clock=[0.0];output=self.root/'result'
        def save(path,cost):
            clock[0]=elapsed
            if stop:(output/'STOP').write_text('fixture user STOP during save')
            return dict(step=2,sha256='a'*64,bytes=1)
        backend=SimpleNamespace(platform=ref['runtime'],prior_elapsed=1,restore=lambda *a:2,
                                validate=lambda:0.1,save=save)
        with patch('research.b1_remaining_kaggle_20261025.gpu_qualification.owner',
                   return_value=dict(pid=1,boot_id='new fixture VM',start_ticks=1)), \
             patch('research.b1_remaining_kaggle_20261025.segment_backend.Backend',return_value=backend), \
             patch('research.b1_remaining_kaggle_20261025.gpu_qualification.fingerprints',return_value=fields), \
             patch('research.b1_remaining_kaggle_20261025.mounted_reference.time.monotonic',side_effect=lambda:clock[0]):
            run(self.root,self.root/'resolved.json',output)

    def test_stop_during_save_cannot_publish_pass(self):
        with self.assertRaisesRegex(RuntimeError,'during save'):self.save_boundary(True,20)
        self.assertFalse((self.root/'result/QUALIFICATION.json').exists())
        self.assertEqual(read(self.root/'result/TERMINAL.json')['status'],'FAILED_NO_REPLAY')

    def test_save_can_finish_within_reserve(self):
        self.save_boundary(False,1775)
        self.assertEqual(read(self.root/'result/TERMINAL.json')['status'],'COMPLETE')

    def test_save_past_hard_deadline_cannot_publish_pass(self):
        with self.assertRaisesRegex(RuntimeError,'during save'):self.save_boundary(False,1800)
        self.assertFalse((self.root/'result/QUALIFICATION.json').exists())

    def test_real_reference_renders_without_changing_original_notebooks(self):
        packet=ROOT/'.runtime/b1_remaining_kaggle_20261025/mounted_reference001/packet'
        historical=ROOT/'research/b1_remaining_kaggle_20261025/qualification001.ipynb'
        original=ROOT/'.runtime/b1_remaining_kaggle_20261025/prepared003/dose30_seed886102/notebook.ipynb'
        before={p:sha(p) for p in (historical,original)}
        result=prepare(packet,self.root/'prepared')
        self.assertFalse(result['provider_submission_allowed'])
        self.assertEqual((result['policy_constructions'],result['validation_calls'],result['optimizer_calls']),(1,1,0))
        code=''.join(read(self.root/'prepared/notebook.ipynb')['cells'][0]['source']);tree=ast.parse(code)
        for node in ast.walk(tree):
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr=='update':
                # All outer updates materialize source overlays; no policy optimizer call.
                self.assertEqual(ast.unparse(node.func.value),'OVERLAY')
        overlays=[]
        for node in ast.walk(tree):
            if isinstance(node,ast.Call) and ast.unparse(node.func)=='OVERLAY.update':
                overlays.append(ast.literal_eval(node.args[0]))
        for overlay in overlays:
            for name,entry in overlay.items():
                import hashlib
                self.assertEqual(hashlib.sha256(entry['text'].encode()).hexdigest(),entry['sha256'])
                self.assertEqual(sha(ROOT/name),entry['sha256'])
        self.assertIn('research.b1_remaining_kaggle_20261025.mounted_reference',code)
        self.assertEqual({p:sha(p) for p in before},before)
        worker=ast.parse(Path(__file__).with_name('mounted_reference.py').read_text())
        self.assertFalse(any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
                             and n.func.attr in ('update','step') and ast.unparse(n.func.value)=='backend'
                             for n in ast.walk(worker)))


if __name__=='__main__':unittest.main()
