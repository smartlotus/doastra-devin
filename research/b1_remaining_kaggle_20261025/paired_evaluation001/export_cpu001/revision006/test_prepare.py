import ast
import copy
import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch
from . import prepare as p


def overlay(source):
    return ast.literal_eval(p.assignment(ast.parse(source),'OVERLAY').value)


class Preparation(unittest.TestCase):
    def test_actual_three_final_bindings_and_unchanged_execution(self):
        original=(p.old.HERE/'worker.py').read_text()
        original_overlay=overlay(original)
        for index in p.MODELS:
            b,receipt,state=p.final_inputs(index)
            worker,notebook=p.generated(index,b)
            current=overlay(worker)
            self.assertEqual(set(current),set(original_overlay))
            for name in current:
                if name!='bridge.py':self.assertEqual(current[name],original_overlay[name])
            before=ast.parse(original);after=ast.parse(worker)
            for tree in (before,after):
                tree.body=[n for n in tree.body if n not in [p.assignment(tree,'OVERLAY'),p.assignment(tree,'FINAL_BINDING')]]
            self.assertEqual(ast.dump(before),ast.dump(after))
            bridge=ast.parse(current['bridge.py']['text'])
            fn=next(n for n in bridge.body if isinstance(n,ast.FunctionDef) and n.name=='validate_final')
            scope={'ITEM':p.MODELS[index]}
            exec(compile(ast.Module(body=[fn],type_ignores=[]),'bridge','exec'),scope)
            scope['validate_final'](p.read(receipt),b)
            for field,value in [('index',10),('unit_id','other/step10000')]:
                bad=dict(b);bad[field]=value
                with self.assertRaises(ValueError):scope['validate_final'](p.read(receipt),bad)
            for field,value in [('cumulative_model_step',9999),('provider_artifact_verified',False)]:
                bad=p.read(receipt);bad[field]=value
                with self.assertRaises(ValueError):scope['validate_final'](bad,b)
            # Outer supervisor remains byte-for-byte equivalent except the worker payload.
            codes=[ast.parse(''.join(n['cells'][0]['source'])) for n in [p.read(p.old.HERE/'notebook.ipynb'),notebook]]
            for tree in codes:
                node=next(n for n in tree.body if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and ast.unparse(n.value.func)=='worker.write_bytes')
                node.value.args=[ast.Constant(value=b'payload')]
            self.assertEqual(ast.dump(codes[0]),ast.dump(codes[1]))

    def test_pending_final_refuses_without_output(self):
        with tempfile.TemporaryDirectory(dir=p.HERE) as tmp:
            output=Path(tmp)/'pending'
            with patch.object(p,'binding',side_effect=ValueError('not committed')):
                with self.assertRaisesRegex(ValueError,'not committed'):p.prepare(43,output,'lotus30/b1-final043-input006')
            self.assertFalse(output.exists())

    def test_prepared_tampering_and_invalid_indices(self):
        with tempfile.TemporaryDirectory(dir=p.HERE) as tmp:
            output=Path(tmp)/'prepared'
            p.prepare(21,output,'lotus30/b1-final021-input006')
            self.assertEqual(p.validate(output)['index'],21)
            with (output/'worker.py').open('ab') as stream:stream.write(b'\n#changed')
            with self.assertRaisesRegex(ValueError,'sources changed'):p.validate(output)
        for index in [10,20,42,44]:
            with self.assertRaises(ValueError):p.final_inputs(index)

    def test_failed_cpu004_cannot_unlock006(self):
        collection=p.ROOT/'reports/b1_remaining_kaggle_20261025/paired_evaluation001/cpu_dispatch004/COLLECTION.json'
        with patch.object(p,'validate',side_effect=AssertionError('must gate first')):
            with self.assertRaisesRegex(ValueError,'Actual exact CPU005'):p.request_values('unused','unused','unused','unused',collection)

    def test_full_collection_gate_and_corruption(self):
        with tempfile.TemporaryDirectory(dir=p.HERE) as tmp:
            root=Path(tmp);export=root/'files/b1_export_cpu001/export';export.mkdir(parents=True)
            payload=b'test-only inference; no model'
            manifest=dict(registered_model=dict(id='dose30_seed886102',dose=30,seed=886102),assets=[dict(relative_path='asset',size_bytes=len(payload),sha256=hashlib.sha256(payload).hexdigest())])
            raw=json.dumps(manifest).encode();(export/'inference').mkdir();(export/'inference/manifest.json').write_bytes(raw)
            with tarfile.open(export/'inference.tar.gz','w:gz') as archive:
                for name,data in [('asset',payload),('manifest.json',raw)]:
                    member=tarfile.TarInfo(name);member.size=len(data);archive.addfile(member,io.BytesIO(data))
            p.write(export.parent/'SUPERVISOR.json',dict(returncode=0,timed_out=False,wall_cap_s=1200))
            counts=dict(torch_load_calls=1,model_constructions=1,forward_calls=1,forward_anchors=2,native_calls=0,provider_calls=0,gpu_calls=0)
            p.write(export/'BRIDGE_RECEIPT.json',dict(status='ORIGINAL_SERIALIZER_CPU_EXPORT_AND_FULL_PACK_READBACK_PASS',source_binding=dict(index=10),original_serializer_sha256='b6e0c7a7b228ad2d11b09ec42aa87ed4cdb6cad2e4d5b644d72a0181db8a2435',counts=counts))
            v=dict(status='COMPLETE',notebook_sha256=p.OLD_NOTEBOOK,exact_code_identity_before_after=True,identity=dict(kernel_id=123,version=1,ref='lotus30/b1-final10000-cpu-export005'),files={str(f.relative_to(root/'files')).replace('\\','/'):dict(bytes=f.stat().st_size,sha256=p.sha(f)) for f in (root/'files').rglob('*') if f.is_file()})
            p.write(root/'COLLECTION.json',v)
            self.assertEqual(p.cpu005_success(root/'COLLECTION.json')['identity']['kernel_id'],123)
            (export/'inference.tar.gz').write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError,'bytes differ'):p.cpu005_success(root/'COLLECTION.json')

    def test_request_preserves_original_settings_and_requires_input_readback(self):
        with tempfile.TemporaryDirectory(dir=p.HERE) as tmp:
            output=Path(tmp)/'prepared';v=p.prepare(32,output,'lotus30/b1-final032-input006')
            receipt=Path(tmp)/'READBACK.json'
            p.write(receipt,dict(status='PRIVATE_VERSION1_INDEX_AND_BYTES_VERIFIED',private=True,dataset_ref=v['input_ref']+'/1',files={name:{k:r[k] for k in ('bytes','sha256')} for name,r in v['input_files'].items()}))
            # Explicit fixture only for as-yet-unavailable real005 collection.
            with patch.object(p,'cpu005_success',return_value={'fixture_only':True}):
                values=p.request_values(output,'lotus30/b1-final032-cpu-export006','B1 final032 CPU006',receipt,'fixture')
                expected=p.old.request_values('lotus30/b1-final032-cpu-export006','B1 final032 CPU006')
                expected['text']=(output/'notebook.ipynb').read_bytes().decode()
                expected['dataset_data_sources'][-1]=v['input_ref']+'/1'
                self.assertEqual(values,expected)
                invalid=p.read(receipt);invalid['files']['state.pt']['sha256']='0'*64
                receipt.write_text(json.dumps(invalid))
                with self.assertRaisesRegex(ValueError,'exact private'):p.request_values(output,'lotus30/b1-final032-cpu-export006','B1 final032 CPU006',receipt,'fixture')


if __name__=='__main__':unittest.main()
