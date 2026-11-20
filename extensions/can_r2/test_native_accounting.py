"""Finite CPU checks of real durable accounting; no MuJoCo or cloud calls."""
from pathlib import Path
import json
import sys
import tempfile
import unittest
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from extensions.can_r2.native_accounting import NativeCalls,function_hooks,read_history
from research.p3a_integration_r1.transactions import PendingUnknown


class AccountingTests(unittest.TestCase):
    def make(self,folder,caps):
        return NativeCalls(folder,caps,'CPU_FIXTURE_NOT_NATIVE',output_bytes=8*1024**2,
                           ledger_bytes=1024**2,free_floor_bytes=1024**2)

    def test_cap_precedes_external_effect(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.runtime') as folder:
            c=self.make(folder,{'physics':1});effects=[]
            self.assertEqual(c.call('physics',lambda:effects.append(1) or 7),7)
            with self.assertRaises(RuntimeError):c.call('physics',lambda:effects.append(2))
            self.assertEqual(effects,[1]);c.close()
            summary,rows=read_history(Path(folder)/'native_calls')
            self.assertEqual(summary['confirmed']['physics'],1);self.assertEqual(len(rows),1)

    def test_exception_is_durable_unknown_and_no_replay(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.runtime') as folder:
            c=self.make(folder,{'compile':2})
            def bad():raise ValueError('fixture compiler failure')
            with self.assertRaises(ValueError):c.call('compile',bad)
            with self.assertRaises(PendingUnknown):c.call('compile',lambda:None)
            c.close()
            with self.assertRaises(PendingUnknown):self.make(folder,{'compile':2})
            summary,rows=read_history(Path(folder)/'native_calls')
            self.assertEqual(summary['charged']['compile'],1)
            self.assertEqual(summary['confirmed']['compile'],0)
            self.assertEqual(rows[0]['status'],'INCOMPLETE_UNKNOWN')

    def test_module_static_method_hooks_preserve_arguments_and_restore(self):
        class Fake:
            def method(self,x,*,add=0):return x+add
            @staticmethod
            def factory(x):return {'x':x}
        module=SimpleNamespace(f=lambda x:x*2)
        original_static=Fake.__dict__['factory'];original_method=Fake.method;original_module=module.f
        with tempfile.TemporaryDirectory(dir=ROOT/'.runtime') as folder:
            c=self.make(folder,{'query':3})
            with function_hooks(c,[(Fake,'factory','query','static'),(Fake,'method','query','method'),(module,'f','query','module')]):
                self.assertEqual(Fake.factory(4),{'x':4})
                self.assertEqual(Fake().method(2,add=3),5)
                self.assertEqual(module.f(6),12)
            self.assertIs(Fake.__dict__['factory'],original_static)
            self.assertIs(Fake.method,original_method);self.assertIs(module.f,original_module)
            self.assertEqual(c.state['confirmed']['query'],3);c.close()

    def test_failed_install_restores_already_installed_hooks(self):
        module=SimpleNamespace(f=lambda:1);original=module.f
        with tempfile.TemporaryDirectory(dir=ROOT/'.runtime') as folder:
            c=self.make(folder,{'query':1})
            with self.assertRaises(AttributeError):
                with function_hooks(c,[(module,'f','query','module'),(module,'missing','query','module')]):pass
            self.assertIs(module.f,original);self.assertEqual(c.state['charged']['query'],0);c.close()

    def test_nested_callback_refuses_second_effect(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.runtime') as folder:
            c=self.make(folder,{'query':2});effects=[]
            with self.assertRaises(PendingUnknown):
                c.call('query',lambda:c.call('query',lambda:effects.append(1)))
            self.assertEqual(effects,[]);self.assertTrue(c.state['failed']);c.close()


if __name__=='__main__':unittest.main(verbosity=2)
