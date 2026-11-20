import ast
import inspect
import json
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch
from . import prepare,serializer_adapter

ORIGINAL=prepare.ROOT/'.runtime/b1_remaining_kaggle_20261025/original_inputs001/cubeplace_unit/inference_export.py'

class Boundary(BaseException):pass

class SerializerBinding(unittest.TestCase):
    def test_exact_original_body_and_anchor_thresholds_unchanged(self):
        raw=ORIGINAL.read_bytes();old=next(n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name=='export')
        new=serializer_adapter.bound_ast(raw).body[0]
        start=next(i for i,n in enumerate(old.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='value' for t in n.targets))
        self.assertEqual([ast.dump(n) for n in new.body[4:]],[ast.dump(n) for n in old.body[start:]])
        text=ast.unparse(new)
        self.assertEqual(text.count('vendor_model.model('),1)
        self.assertEqual(text.count('policy.predict_action_chunk('),1)
        self.assertIn("anchors = [(0, 0), (0, ds.rows[0]['frames'] // 2)]",text)
        self.assertIn('rtol=1.3e-06',text);self.assertIn('atol=1e-05',text)
        self.assertNotIn('TERMINAL.json',text)

    def test_actual_generated_callable_reaches_exact_load_with_bound_state(self):
        module=types.ModuleType('original_fixture');module.__file__=str(ORIGINAL)
        target=serializer_adapter.bind(module)
        self.assertEqual(list(inspect.signature(target).parameters),['root','run','model_id','destination','outer','data','result','record','obj','receipt'])
        calls=[]
        torch=types.ModuleType('torch')
        def load(*args,**kwargs):calls.append((args,kwargs));raise Boundary()
        torch.load=load
        safe=types.ModuleType('safetensors.torch');safe.save_file=lambda *a:None;safe.load_file=lambda *a:None
        stubs={'numpy':types.ModuleType('numpy'),'torch':torch,'safetensors':types.ModuleType('safetensors'),'safetensors.torch':safe}
        with patch.dict(sys.modules,stubs):
            with self.assertRaises(Boundary):
                serializer_adapter.serialize(module,Path('root'),Path('run'),'dose30_seed886102',Path('out'),{},
                    {'experiment':{'model_order':[{'id':'dose30_seed886102','seed':886102,'dose':30}]}},{},{},Path('exact-state.pt'),Path('exact-acceptance.json'))
        self.assertEqual(calls,[((Path('exact-state.pt'),),{'map_location':'cpu','weights_only':False})])
        self.assertFalse(hasattr(module,'serialize'))

    def test_wrong_original_source_rejected(self):
        with self.assertRaises(ValueError):serializer_adapter.bound_ast(ORIGINAL.read_bytes()+b'\n')

    def test_only_bridge_binding_changes_and_original_scientific_scope(self):
        prepare.validate()
        def overlay(path):
            return next(ast.literal_eval(n.value) for n in ast.parse(path.read_bytes()).body if isinstance(n,ast.Assign)
                and any(isinstance(t,ast.Name) and t.id=='OVERLAY' for t in n.targets))
        old=overlay(prepare.OLD/'worker.py');new=overlay(prepare.HERE/'worker.py')
        self.assertEqual(set(new)-set(old),{'serializer_adapter.py'})
        for key in old:
            if key!='bridge.py':self.assertEqual(old[key],new[key])
        restored=new['bridge.py']['text'].replace('from serializer_adapter import serialize\n        output=serialize(original,','output=original.serialize(')
        self.assertEqual(restored,old['bridge.py']['text'])
        self.assertEqual(new['serializer_adapter.py']['sha256'],prepare.sha(prepare.HERE/'serializer_adapter.py'))

    def test_new_request_preserves_original_finite_scope_and_inputs(self):
        from research.b1_remaining_kaggle_20261025.paired_evaluation001.cpu_dispatch001.dispatch import request_values
        old=request_values();new=prepare.request_values('lotus30/b1-cpu005-fixture','B1 CPU005 fixture')
        for key in old:
            if key not in ('text','slug','new_title'):self.assertEqual(old[key],new[key])
        with self.assertRaises(ValueError):prepare.request_values('lotus30/b1-final10000-cpu-export004','old')

if __name__=='__main__':unittest.main()
