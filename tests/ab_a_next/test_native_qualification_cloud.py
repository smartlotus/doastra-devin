"""Prepared source identities and cloud orchestration boundaries;no GPU imports."""
import ast
import base64
import copy
import hashlib
import importlib
import io
import json
import lzma
from pathlib import Path
import sys
import tarfile
import tempfile
import time
import unittest

TASK=Path(__file__).resolve().parents[2];sys.path.insert(0,str(TASK/'research/ab_a_next'))
c=importlib.import_module('native_qualification_cloud')
PREP=TASK/'plans/20261112_ab_a_next/native_qualification_002'


class CloudPreparationTests(unittest.TestCase):
    def temp(self):
        local=TASK/'.ops/local';local.mkdir(exist_ok=True,parents=True)
        return tempfile.TemporaryDirectory(prefix='native-cloud-fixture-',dir=local)

    def test_exact_prepared_bundle_reconstructs_original_and_new_sources(self):
        spec=json.loads((PREP/'SPEC.json').read_bytes());c.validate_spec(spec)
        code=''.join(json.loads((PREP/'notebook.ipynb').read_bytes())['cells'][0]['source'])
        node,=[n for n in ast.walk(ast.parse(code)) if isinstance(n,ast.Assign)
            and any(isinstance(t,ast.Name) and t.id=='bundle' for t in n.targets)]
        body=base64.b64decode(node.value.args[0].value)
        self.assertEqual(len(body),spec['source_bundle']['bytes'])
        self.assertEqual(hashlib.sha256(body).hexdigest(),spec['source_bundle']['sha256'])
        modules=json.loads(lzma.decompress(body))
        self.assertEqual(modules.keys(),spec['modules'].keys())
        for name,encoded in modules.items():
            decoded=base64.b64decode(encoded)
            self.assertEqual(hashlib.sha256(decoded).hexdigest(),spec['modules'][name],name)
        self.assertEqual(spec['modules']['qualification_process.py'],c.sha(TASK/'research/ab_a_next/qualification_process.py'))
        for name in ('native_qualification.py','native_checkpoint.py','native_branch_adapter.py','native_qualification_worker.py','native_qualification_cloud.py'):
            self.assertEqual(spec['modules'][name],c.sha(TASK/'research/ab_a_next'/name))
        self.assertEqual(spec['constraints']['optimizer_updates'],0)
        self.assertEqual(spec['constraints']['fresh_OS_workers'],40)

    def test_scope_drift_refuses_even_if_the_development_binding_is_recomputed(self):
        original=json.loads((PREP/'SPEC.json').read_bytes())
        for field,value in [('active_seconds',1501),('device','cpu'),('mode','PAIR_COLLECTION_AND_FIT')]:
            bad=copy.deepcopy(original);bad[field]=value;bad.pop('binding')
            bad['binding']=hashlib.sha256(json.dumps(bad,sort_keys=True,separators=(',',':')).encode()).hexdigest()
            with self.subTest(field=field),self.assertRaises(ValueError):c.validate_spec(bad)

    def test_read_only_budget_view_preserves_pending_and_rejects_foreign_binding(self):
        with self.temp() as directory:
            path=Path(directory);spec=dict(run_id='test',binding='a'*64);view=c.BudgetView(path,spec)
            self.assertEqual(view.counts,c.ZERO_COUNTS);self.assertFalse((path/'BUDGET.json').exists())
            value=dict(run_id='test',binding='a'*64,pending='charged-unknown',counts=dict(c.ZERO_COUNTS,controls=1))
            (path/'BUDGET.json').write_text(json.dumps(value));self.assertEqual(view.value,value)
            value['binding']='b'*64;(path/'BUDGET.json').write_text(json.dumps(value))
            with self.assertRaises(ValueError):_ = view.counts

    def test_stage_verifies_all171_members_materializes_only_four_without_overwrite(self):
        with self.temp() as directory:
            root=Path(directory);archive=root/'source.tar.gz';files={f'original_{i:03}.bin':str(i).encode() for i in range(171)}
            with tarfile.open(archive,'x:gz') as stream:
                for name,body in files.items():
                    row=tarfile.TarInfo(name);row.size=len(body);stream.addfile(row,io.BytesIO(body))
            pins=[dict(name=n,bytes=len(b),sha256=hashlib.sha256(b).hexdigest()) for n,b in files.items()]
            entry=dict(uploaded=dict(bytes=archive.stat().st_size,sha256=c.sha(archive)),files=pins)
            admission=dict(source_archive_sha256=c.sha(archive),cuts=[dict(metadata=pins[0],native=pins[1]),dict(metadata=pins[2],native=pins[3])])
            out=root/'selected';proof=c.stage_historical(archive,entry,admission,out,time.monotonic()+10)
            self.assertEqual(proof['verified_members'],171);self.assertEqual(len(list(out.iterdir())),4)
            with self.assertRaises(FileExistsError):c.stage_historical(archive,entry,admission,out,time.monotonic()+10)
            bad=copy.deepcopy(entry);bad['files'][-1]['sha256']='c'*64
            with self.assertRaises(ValueError):c.stage_historical(archive,bad,admission,root/'corrupt',time.monotonic()+10)


if __name__=='__main__':unittest.main()
