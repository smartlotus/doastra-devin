import ast
import copy
import hashlib
import runpy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from . import mounted_inputs as mounted
from .prepare_inputs import BASE,READER,OLD,NEW,revise


class MountedTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2]/'.runtime/mx_kaggle_20261025')
        self.root=Path(self.temp.name)

    def tearDown(self):self.temp.cleanup()

    def test_module_entry_uses_canonical_binding_context(self):
        with patch.object(mounted,'main') as canonical:
            runpy.run_module('research.mx_kaggle_20261025.mounted_inputs',run_name='__main__')
        canonical.assert_called_once_with()

    def test_original_source_only_transport_branch_changes(self):
        original=(BASE/READER).read_bytes();revised=revise(original)
        newline=b'\r\n' if b'\r\n' in original else b'\n'
        self.assertEqual(revised.replace(NEW.encode().replace(b'\n',newline),OLD.encode().replace(b'\n',newline)),original)
        before=ast.parse(original);after=ast.parse(revised)
        for left,right in zip(before.body,after.body):
            if getattr(left,'name',None)!='validate_delivery':self.assertEqual(ast.dump(left),ast.dump(right))
        with self.assertRaises(ValueError):revise(revised)

    def test_ranges_reject_wrong_descriptor_order_and_truncation(self):
        path=self.root/'data.tar';path.write_bytes(b'original')
        ref=dict(bytes=8,sha256=hashlib.sha256(b'original').hexdigest())
        descriptor=dict(artifact=ref,parts=[dict(index=1,offset=0,**ref)])
        self.assertEqual(mounted.ranges(path,descriptor),dict(parts=1,**ref))
        for field,value in [('index',2),('offset',1),('sha256','0'*64)]:
            bad=copy.deepcopy(descriptor);bad['parts'][0][field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):mounted.ranges(path,bad)
        path.write_bytes(b'truncate')
        with self.assertRaises(ValueError):mounted.ranges(path,descriptor)

    def test_wrong_model_and_existing_conflict_refused(self):
        source=self.root/'source';source.write_bytes(b'checkpoint')
        ref=dict(bytes=10,sha256=mounted.sha(source));target=self.root/'target'
        mounted.retain(source,target,ref);self.assertEqual(target.read_bytes(),source.read_bytes())
        wrong=self.root/'wrong';wrong.write_bytes(b'bad')
        with self.assertRaises(ValueError):mounted.retain(wrong,self.root/'new',ref)
        with self.assertRaises(ValueError):mounted.retain(source,wrong,ref)
        self.assertEqual(wrong.read_bytes(),b'bad')

    def test_proof_requires_external_binding_and_explicit_schema(self):
        with patch.object(mounted,'_BOUND',None):
            with self.assertRaisesRegex(ValueError,'Caller'):mounted.verified_proof({},dict(environment_plan_sha256='0'*64))
        provider={'artifact':{}}
        with patch.object(mounted,'_BOUND',(self.root,'1'*64)),patch.object(mounted,'metadata',return_value=({},dict(provider=provider))):
            for proof in ({},{'status':'MX_ORDERED_TAR_PROVIDER_DESCRIPTOR_AND_ARCHIVE_VERIFIED'},
                          {'schema':'unknown'},{'schema':mounted.SCHEMA,'status':mounted.STATUS,'fresh_provider_GETs':1}):
                with self.subTest(proof=proof),self.assertRaises(ValueError):mounted.verified_proof(provider,proof)


if __name__=='__main__':unittest.main()
