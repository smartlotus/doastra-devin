"""Source-generation and synthetic archive counterexamples; no runtime/model calls."""
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import overlay as o

class Tests(unittest.TestCase):
    def test_path_and_duplicate_rejection(self):
        for p in ('../x','/x','a/../x','a\\x','C:/x','a//x','a/./x'):
            with self.subTest(path=p),self.assertRaises(ValueError):o.relative(p)
        with self.assertRaises(ValueError):o.names_unique(['a','a'])
    def test_wrong_scope(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as d:
            p=Path(d)/'scope.json';p.write_text('{}')
            with self.assertRaises(ValueError):o.validate_scope(p)
    def test_missing_or_corrupt_dependency(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as d:
            p=Path(d)/'a.tar'
            with tarfile.open(p,'w') as t:
                info=tarfile.TarInfo('a');info.size=1;t.addfile(info,io.BytesIO(b'x'))
            for record in [dict(kind='tar_members',members={'missing':'0'}),dict(kind='tar_members',members={'a':'0'}),dict(kind='file',bytes=1,sha256='wrong')]:
                with self.assertRaises(ValueError):o.audit_dependency(p,record)
    def test_real_source_generation_and_boundaries(self):
        parent=o.ROOT/'reports/b2_kaggle_20261026/student_forward073';parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent) as d:
            bundle=Path(d)/'bundle';m=o.build(bundle);o.verify_bundle(bundle)
            self.assertEqual(len(m['reuse_dependencies']),3)
            self.assertNotIn(next(k for k in m['reuse_dependencies'] if k.endswith('model.safetensors')),m['small_sources'])
            self.assertEqual(o.sha(bundle/'source'/o.SCOPE),o.SCOPE_SHA)
            reuse=Path(d)/'reuse.json';o.write(reuse,{})
            with self.assertRaises(ValueError):o.materialize(bundle,reuse,Path(d)/'new')
            reuse.unlink();o.write(reuse,{k:'missing' for k in m['reuse_dependencies']})
            with self.assertRaises(ValueError):o.materialize(bundle,reuse,bundle/'overlap')
            bad=json.loads((bundle/'OVERLAY.json').read_bytes());bad['budget']['max_queries']=115
            (bundle/'OVERLAY.json').write_text(json.dumps(bad))
            with self.assertRaises(ValueError):o.verify_bundle(bundle)

    def test_hardlink_stage_and_no_copy_fallback_synthetic_dependencies(self):
        parent=o.ROOT/'reports/b2_kaggle_20261026/student_forward073'
        with tempfile.TemporaryDirectory(dir=parent) as d:
            d=Path(d);bundle=d/'bundle';m=o.build(bundle)
            source=d/'synthetic.bin';source.write_bytes(b'not scientific data')
            fake=dict(m);fake['reuse_dependencies']={k:dict(kind='file',bytes=source.stat().st_size,sha256=o.sha(source)) for k in m['reuse_dependencies']}
            reuse=d/'reuse.json';o.write(reuse,{k:str(source) for k in fake['reuse_dependencies']})
            with patch.object(o,'verify_bundle',return_value=fake):
                result=o.materialize(bundle,reuse,d/'staged')
                self.assertEqual(result['model_calls'],0)
                for name in fake['reuse_dependencies']:
                    self.assertTrue((d/'staged'/name).samefile(source))
                with self.assertRaises(ValueError):o.materialize(bundle,reuse,d/'staged')
                with patch.object(o.os,'link',side_effect=OSError('synthetic cross-device refusal')):
                    with self.assertRaises(OSError):o.materialize(bundle,reuse,d/'failed')
                self.assertFalse((d/'failed'/'STAGING073.json').exists())

if __name__=='__main__':unittest.main()
