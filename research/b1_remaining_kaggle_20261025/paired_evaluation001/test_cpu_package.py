import ast
import hashlib
import json
from pathlib import Path
import unittest

class PackageTests(unittest.TestCase):
    def test_embedded_sources_and_finite_cpu_scope(self):
        folder=Path(__file__).with_name('export_cpu001')/'revision002'
        nb=json.loads((folder/'notebook.ipynb').read_bytes())
        code=''.join(nb['cells'][0]['source']);tree=ast.parse(code)
        worker=next(ast.literal_eval(n.value.args[0]) for n in tree.body if isinstance(n,ast.Expr)
                    and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Attribute) and n.value.func.attr=='write_text')
        wt=ast.parse(worker)
        overlay=next(ast.literal_eval(n.value) for n in wt.body if isinstance(n,ast.Assign)
                     and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='OVERLAY')
        for name,ref in overlay.items():
            self.assertEqual(hashlib.sha256(ref['text'].encode()).hexdigest(),ref['sha256'],name)
            ast.parse(ref['text'])
        self.assertNotIn("for phase in ('continuous','restored')",worker)
        self.assertIn("CUDA_VISIBLE_DEVICES=''",worker)
        self.assertIn('1170-(time.monotonic()-started)',code)
        self.assertIn("signal.SIGKILL",code)
        bridge=overlay['bridge.py']['text']
        self.assertNotIn('torch.set_num_threads=lambda',bridge)
        self.assertIn('original.serialize(',bridge)
        self.assertIn("receipt['raw_field_fingerprints']['model']",bridge)

if __name__=='__main__':unittest.main()
