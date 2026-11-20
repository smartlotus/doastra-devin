import ast
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from . import expanded_restore as r
from . import notebook as n


class ExpandedRestoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=n.REPORT)
        self.addCleanup(self.tmp.cleanup)
        self.mount = Path(self.tmp.name)
        (self.mount/'wheels').mkdir()
        rows = []
        for name, body in [('wheels/test.whl', b'wheel'), ('linux_requirements.lock', b'locked')]:
            (self.mount/name).write_bytes(body)
            rows.append(dict(relative_path=name, size_bytes=len(body), sha256=hashlib.sha256(body).hexdigest()))
        (self.mount/'manifest.json').write_text(json.dumps({'assets': rows}))
        self.manifest_sha = r.sha(self.mount/'manifest.json')

    def verify(self):
        return r.verify_assets(self.mount, lambda: None, self.manifest_sha, 2)

    def test_every_asset_hash_and_extra_file_fail_closed(self):
        self.assertEqual(self.verify(), self.mount.resolve())
        (self.mount/'wheels/test.whl').write_bytes(b'wrong')
        with self.assertRaisesRegex(ValueError, 'member bytes'):
            self.verify()
        (self.mount/'wheels/test.whl').write_bytes(b'wheel')
        (self.mount/'wheels/unexpected.whl').write_bytes(b'extra')
        with self.assertRaisesRegex(ValueError, 'Unexpected|extra'):
            self.verify()

    def test_manifest_change_and_stop_preserved(self):
        with self.assertRaisesRegex(RuntimeError, 'STOP'):
            r.verify_assets(self.mount, lambda: (_ for _ in ()).throw(RuntimeError('STOP')), self.manifest_sha, 2)
        (self.mount/'manifest.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'manifest differs'):
            self.verify()

    def test_hash_stop_checked_within_large_member(self):
        p=self.mount/'large.fixture';p.write_bytes(b'x'*(3*1024*1024))
        checks=[]
        def stop():
            checks.append(1)
            if len(checks)==2:raise RuntimeError('STOP during hash')
        with self.assertRaisesRegex(RuntimeError,'during hash'):
            r.sha(p,stop)
        self.assertEqual(len(checks),2)

    def test_root_alias_allowed_but_member_symlink_rejected(self):
        with tempfile.TemporaryDirectory(dir=n.REPORT) as folder:
            alias=Path(folder)/'mounted'
            try:alias.symlink_to(self.mount.resolve(),target_is_directory=True)
            except OSError as exc:self.skipTest('OS symlink privilege unavailable: '+type(exc).__name__)
            self.assertEqual(r.verify_assets(alias,lambda:None,self.manifest_sha,2),self.mount.resolve())
            wheel=self.mount/'wheels/test.whl';wheel.unlink()
            wheel.symlink_to(self.mount/'linux_requirements.lock')
            with self.assertRaisesRegex(ValueError,'Symlink'):
                r.verify_assets(alias,lambda:None,self.manifest_sha,2)

    def test_exact_three_ast_changes_keep_original_semantics(self):
        source = (n.original.old.COLD/'research/pusht_formal_eval_20261024/restore_environment.py').read_bytes()
        original_fn = next(x for x in ast.parse(source).body if isinstance(x, ast.FunctionDef) and x.name == 'restore')
        changed = r.transformed_restore(source).body[0]
        # Reverse just the declared transport/receipt changes and require complete AST equality.
        binds = [x for x in changed.body if isinstance(x, ast.Expr) and isinstance(x.value, ast.Call)
                 and isinstance(x.value.func, ast.Name) and x.value.func.id == '_bind_training_mount']
        self.assertEqual(len(binds), 1); changed.body.remove(binds[0])
        loops = [x for x in changed.body if isinstance(x, ast.For) and ast.unparse(x.iter) == "[('native', native_ref)]"]
        self.assertEqual(len(loops), 1)
        loops[0].iter = ast.parse("[('training', training_ref), ('native', native_ref)]", mode='eval').body
        receipt = next(x for x in changed.body if isinstance(x, ast.Assign)
                       and any(isinstance(t, ast.Name) and t.id == 'receipt' for t in x.targets))
        self.assertEqual(len(receipt.value.keywords[-5:]), 5)
        receipt.value.keywords = receipt.value.keywords[:-5]
        self.assertEqual(ast.dump(original_fn, include_attributes=False), ast.dump(changed, include_attributes=False))
        with self.assertRaisesRegex(ValueError, 'source hash'):
            r.transformed_restore(source+b'\n')


if __name__ == '__main__':
    unittest.main()
