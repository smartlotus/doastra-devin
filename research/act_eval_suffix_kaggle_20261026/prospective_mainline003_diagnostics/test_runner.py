import ast
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from . import notebook as n, runner as r, expanded_restore as e


class RunnerTests(unittest.TestCase):
    def test_bootstrap_only_injects_existing_restore_argument(self):
        path = n.original.old.COLD/'research/act_eval_suffix_20261024/bootstrap.py'
        old = ast.parse(path.read_bytes())
        nodes = [x for x in old.body if isinstance(x, ast.FunctionDef) and x.name in ('execute','main')]
        changed = r.bootstrap_tree(path.read_bytes())
        call = next(x for x in ast.walk(changed.body[0]) if isinstance(x,ast.Call)
                    and isinstance(x.func,ast.Name) and x.func.id=='prepare')
        self.assertEqual(call.keywords[0].arg, 'restore_environment')
        call.keywords=[]
        self.assertEqual(ast.dump(ast.Module(body=nodes,type_ignores=[])), ast.dump(changed))

    def test_original_outer_argv_preserves_exit(self):
        from research.act_eval_suffix_20261024 import outer_launcher
        with patch.object(r,'binding',return_value={}), patch.object(outer_launcher,'run',return_value=9) as run:
            self.assertEqual(r.main('outer', n.REPORT, 'fixed-binding'), 9)
        argv=run.call_args.kwargs['argv']
        self.assertEqual(argv[5], 'bootstrap')
        self.assertEqual(argv[-2:], ['--binding-sha','fixed-binding'])
        self.assertEqual(Path(argv[4]).resolve(),Path(r.__file__).resolve())

    def test_overlay_binds_every_new_source_and_only_changes_command(self):
        old=n.original_payload()['overlay']; new=n.revision_overlay()
        path='research/act_eval_suffix_kaggle_20261026/prospective_mainline001/runtime.py'
        oldtree=ast.parse(old[path]['body']); newtree=ast.parse(new[path]['body'])
        oldworker=next(x for x in oldtree.body if isinstance(x,ast.FunctionDef) and x.name=='worker')
        newworker=next(x for x in newtree.body if isinstance(x,ast.FunctionDef) and x.name=='worker')
        def command(fn):
            return next(x for x in ast.walk(fn) if isinstance(x,ast.Assign)
                and any(isinstance(t,ast.Name) and t.id=='command' for t in x.targets))
        self.assertIn('runner.py',ast.unparse(command(newworker)))
        command(newworker).value=command(oldworker).value
        self.assertEqual(ast.dump(oldtree),ast.dump(newtree))
        prefix='research/act_eval_suffix_kaggle_20261026/prospective_mainline003_diagnostics/'
        revision=json.loads(new[prefix+'REVISION.json']['body'])
        for name,digest in revision['sources'].items():
            self.assertEqual(new[prefix+name]['sha256'],digest)

    def test_full_112_member_mount_rejects_last_member_corruption(self):
        with tempfile.TemporaryDirectory(dir=n.REPORT) as folder:
            mount=Path(folder); (mount/'wheels').mkdir();rows=[]
            for i in range(111):
                p=mount/'wheels'/('fixture%03d.whl'%i);p.write_bytes(str(i).encode())
                rows.append(dict(relative_path=p.relative_to(mount).as_posix(),size_bytes=p.stat().st_size,sha256=e.sha(p)))
            lock=mount/'linux_requirements.lock';lock.write_bytes(b'fixture-lock')
            rows.append(dict(relative_path=lock.name,size_bytes=lock.stat().st_size,sha256=e.sha(lock)))
            (mount/'manifest.json').write_text(json.dumps(dict(assets=rows)))
            digest=e.sha(mount/'manifest.json')
            self.assertEqual(e.verify_assets(mount,lambda:None,digest),mount.resolve())
            lock.write_bytes(b'corruption')
            with self.assertRaisesRegex(ValueError,'member bytes'):
                e.verify_assets(mount,lambda:None,digest)


if __name__=='__main__':unittest.main()
