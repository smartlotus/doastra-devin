import ast
import importlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from . import process_chain as c, runner, notebook as n


class ProcessChainTests(unittest.TestCase):
    def test_only_launch_argv_and_worker_prefix_import_change(self):
        for mode,name in (('job','job_launcher'),('cloud','cloud_job'),('worker','run_worker')):
            module=importlib.import_module('research.act_eval_suffix_20261024.'+name)
            source=Path(module.__file__).read_bytes(); fn='run' if mode=='worker' else 'main'
            original=ast.Module(body=[x for x in ast.parse(source).body if isinstance(x,ast.FunctionDef) and x.name==fn],type_ignores=[])
            changed=c.tree(source,mode)
            if mode!='worker':
                target='Popen' if mode=='job' else 'dispatch'
                def call(tree):
                    return next(x for x in ast.walk(tree) if isinstance(x,ast.Call)
                        and ((isinstance(x.func,ast.Attribute) and x.func.attr==target)
                             or (isinstance(x.func,ast.Name) and x.func.id==target)))
                self.assertEqual(call(changed).args[0].func.id,'_next_argv004')
                call(changed).args[0]=call(original).args[0]
            else:
                imported=next(x for x in ast.walk(original) if isinstance(x,ast.ImportFrom) and x.module=='research.act_eval_resume_20261024.preload')
                class Undo(ast.NodeTransformer):
                    def visit_Assign(self,node):
                        if isinstance(node.value,ast.Name) and node.value.id=='_prefix_ensure004':return imported
                        return node
                changed=Undo().visit(changed)
            self.assertEqual(ast.dump(original),ast.dump(changed))
            with self.assertRaisesRegex(ValueError,'source differs'):
                c.tree(source+b'\n# drift',mode)

    def test_runner_dispatch_modes_use_new_bound_entry(self):
        for mode,next_mode in (('job','cloud'),('cloud','worker')):
            with patch.object(runner,'binding',return_value={}),patch.object(c,'entry') as entry:
                entry.return_value=lambda base:None
                runner.main(mode,n.REPORT,'bound-hash')
                argv=entry.call_args.kwargs['next_argv'](n.REPORT)
                self.assertEqual(argv[5],next_mode)
                self.assertEqual(argv[-2:],['--binding-sha','bound-hash'])
                self.assertEqual(Path(argv[4]),Path(runner.__file__).resolve())

    def test_worker_uses_adapter_and_actual_deployed_config(self):
        with tempfile.TemporaryDirectory(dir=n.REPORT) as folder:
            root=Path(folder);(root/'CONFIG_DEPLOYED.json').write_text('{"fixture":true}')
            with patch.object(runner,'binding',return_value={}),patch.object(c,'entry') as entry:
                called=[];entry.return_value=lambda base,config:called.append((base,config))
                runner.main('worker',root,'hash')
                self.assertIn('original_restore',entry.call_args.kwargs)
                self.assertIn('original_preload',entry.call_args.kwargs)
                self.assertEqual(called,[(root.resolve(),{'fixture':True})])
