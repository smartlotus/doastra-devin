from pathlib import Path
import json
import sys
import tempfile
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from extensions.can_r2.prerequisite_worker import fingerprint,digest,canonical_xml


class PrerequisiteHelperTests(unittest.TestCase):
    def test_reset_digest_detects_omitted_or_mutated_memory(self):
        first=dict(qpos=np.array([1.]),gripper=np.array([0.]),rng=(1,2,3))
        other=dict(qpos=np.array([1.]),gripper=np.array([.2]),rng=(1,2,3))
        self.assertNotEqual(digest(first),digest(other))
        self.assertEqual(digest(first),digest(dict(reversed(list(first.items())))))
        with self.assertRaises(ValueError):fingerprint(object())
        with self.assertRaises(ValueError):fingerprint(np.array([object()],dtype=object))

    def test_xml_identity_rejects_path_escape_and_asset_tamper(self):
        import hashlib
        with tempfile.TemporaryDirectory(dir=ROOT/'.runtime') as folder:
            root=Path(folder);(root/'mesh.stl').write_bytes(b'fixtureasset')
            assets={'mesh.stl':dict(bytes=12,sha256=hashlib.sha256(b'fixtureasset').hexdigest())}
            xml='<mujoco><asset><mesh name="m" file="/old/robosuite/models/assets/mesh.stl"/></asset></mujoco>'
            self.assertIn(str(root/'mesh.stl'),canonical_xml(xml,root,assets))
            (root/'mesh.stl').write_bytes(b'changedasset')
            with self.assertRaises(ValueError):canonical_xml(xml,root,assets)
            with self.assertRaises(ValueError):canonical_xml(xml.replace('mesh.stl','../outside.stl'),root,assets)

    def test_new_helpers_never_imported_simulator(self):
        self.assertNotIn('mujoco',sys.modules)
        self.assertNotIn('robosuite',sys.modules)

    def test_callable_semantics_and_mutable_closure_are_not_object_addresses(self):
        import hashlib
        def factory(values):
            return lambda:values[0]
        first=factory([1]);second=factory([1])
        source=Path(__file__).resolve();inventory={str(source):hashlib.sha256(source.read_bytes()).hexdigest()}
        self.assertEqual(digest(first,callable_sources=inventory),digest(second,callable_sources=inventory))
        second.__closure__[0].cell_contents[0]=2
        self.assertNotEqual(digest(first,callable_sources=inventory),digest(second,callable_sources=inventory))
        with self.assertRaisesRegex(ValueError,'source not'):digest(first)


if __name__=='__main__':unittest.main(verbosity=2)
