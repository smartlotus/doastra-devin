"""Three bounded offline counterexamples; no native imports or network."""
import sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from analyze import graph,imports,verified_cache

class Counterexamples(unittest.TestCase):
    def test_parent_initializer_adds_hidden_dependency(self):
        sources={'fixture':(b'import hidden_dependency',True,'fixture/__init__.py'),
                 'fixture.leaf':(b'x=1',False,'fixture/leaf.py')}
        g=graph(['fixture.leaf'],sources)
        self.assertIn('hidden_dependency',g['external'])
        self.assertEqual(set(g['modules']),{'fixture','fixture.leaf'})
    def test_relative_type_only_and_lazy_are_distinct(self):
        edges,dynamic=imports(b'from .sibling import X\nif TYPE_CHECKING:\n import typing_only\ndef f():\n import deferred\n return importlib.import_module(name)\n','pkg.leaf',False)
        self.assertIn(('pkg.sibling',1,False,False),edges)
        self.assertTrue(next(e for e in edges if e[0]=='typing_only')[2])
        self.assertTrue(next(e for e in edges if e[0]=='deferred')[2])
        self.assertTrue(any('import_module' in d['call'] for d in dynamic))
    def test_real_failed_partials_do_not_override_success(self):
        cache,ok,rejected=verified_cache()
        self.assertTrue(any(r['path'].endswith('metadata_torchvision_0.25.0.json') for r in rejected))
        self.assertTrue(cache[('torchvision','0.25.0')][1]['path'].endswith('_retry1.json'))
        self.assertIn(('datasets','4.0.0'),cache)

if __name__=='__main__': unittest.main(verbosity=2)
