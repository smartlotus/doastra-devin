"""Transport fixtures exercise uploads/readbacks without any provider or model."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import zipfile

from research.pusht_formal_act_20261024.portable_unit.manifest import atomic,sha,digest,read
from .dataset_transport import validate,create_once,reconcile
from .predecessor_packet import package
from . import test_prepare_unit as preparation_fixtures
from .prepare_unit import prepare


def fixture_packet(root):
    root=Path(root);root.mkdir()
    (root/'state.pt').write_bytes(b'TRANSPORT FIXTURE ONLY; not a Torch checkpoint.\n')
    atomic(root/'B1_PREDECESSOR_ACCEPTANCE.json',dict(status='TRANSPORT_FIXTURE_ONLY',model_input_admitted=False))
    files={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in root.iterdir()}
    value=dict(schema='b1.predecessor-input.v1',role='TRANSPORT_FIXTURE_ONLY',files=files,
        private=True,version=1,automatic_replay=False,model_input_admitted=False)
    value['packet_id']=digest(value);value['dataset_ref']='lotus30/b1-predecessor-transport-003-'+value['packet_id'][:10]
    atomic(root/'PACKET.json',value)
    name=value['dataset_ref'].split('/')[1]
    atomic(root/'dataset-metadata.json',dict(title=name,id=value['dataset_ref'],licenses=[dict(name='CC0-1.0')]))
    return value


class API:
    def __init__(self):self.files={};self.calls=0;self.fail_create=False;self.zip=False;self.fail_download=False
    def with_retry(self,func,max_retries=10):
        def call():
            for index in range(max_retries):
                try:return func()
                except TimeoutError:
                    if index==max_retries-1:raise
        return call
    def dataset_create_new(self,folder,**kwargs):
        assert kwargs==dict(public=False,quiet=True,convert_to_csv=False,dir_mode='skip')
        def create_dataset():
            self.calls+=1
            self.files={p.name:p.read_bytes() for p in Path(folder).iterdir() if p.name!='dataset-metadata.json'}
            if self.fail_create:raise TimeoutError('fixture after provider receive')
            return SimpleNamespace(to_dict=lambda:dict(status='fixture created'))
        return self.with_retry(create_dataset)()
    def dataset_list_files(self,ref,**kwargs):
        assert ref.endswith('/1')
        return SimpleNamespace(error_message=None,next_page_token=None,
            dataset_files=[SimpleNamespace(name=k,total_bytes=len(v)) for k,v in self.files.items()])
    def dataset_download_file(self,ref,name,path,**kwargs):
        assert ref.endswith('/1')
        dest=Path(path)/name
        if self.fail_download:
            self.fail_download=False;dest.write_bytes(b'partial');raise TimeoutError('fixture download')
        if self.zip:
            with zipfile.ZipFile(str(dest)+'.zip','w') as z:z.writestr(name,self.files[name])
        else:dest.write_bytes(self.files[name])


class TransportTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2]/'.runtime')
        self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        self.packet=self.root/'packet';fixture_packet(self.packet)
        self.op=self.root/'operation';self.api=API()
    def readback(self,describe=lambda *args:dict(private=True,version=1)):
        return reconcile(self.packet,self.op,self.api,describe=describe)
    def test_private_create_index_and_all_bytes(self):
        create_once(self.packet,self.op,self.api);result=self.readback()
        self.assertEqual(result['status'],'PRIVATE_VERSION1_INDEX_AND_BYTES_VERIFIED')
        self.assertFalse(result['model_input_admitted'])
        self.assertEqual(self.readback(),result)
        with self.assertRaises(FileExistsError):create_once(self.packet,self.op,self.api)
        self.assertEqual(self.api.calls,1)
    def test_reference_role_is_transported_without_formal_predecessor_descriptor(self):
        # Test-only bytes; this is not evidence of an ACT reference or GPU mount.
        (self.packet/'B1_PREDECESSOR_ACCEPTANCE.json').rename(self.packet/'B1_REFERENCE.json')
        packet=read(self.packet/'PACKET.json');packet['role']='QUALIFIED_REFERENCE_ONLY'
        packet['files']['B1_REFERENCE.json']=packet['files'].pop('B1_PREDECESSOR_ACCEPTANCE.json')
        packet['packet_id']=digest({k:v for k,v in packet.items() if k not in ('packet_id','dataset_ref')})
        atomic(self.packet/'PACKET.json',packet,replace=True)
        create_once(self.packet,self.op,self.api)
        result=self.readback()
        self.assertEqual(result['role'],'QUALIFIED_REFERENCE_ONLY')
        self.assertFalse(result['model_input_admitted'])
        packet['role']='ACCEPTED_B1_PREDECESSOR'
        packet['packet_id']=digest({k:v for k,v in packet.items() if k not in ('packet_id','dataset_ref')})
        atomic(self.packet/'PACKET.json',packet,replace=True)
        with self.assertRaisesRegex(ValueError,'receipt and capsule'):validate(self.packet)
    def test_unknown_create_reconciles_without_another_write(self):
        self.api.fail_create=True
        with self.assertRaises(TimeoutError):create_once(self.packet,self.op,self.api)
        with self.assertRaises(FileExistsError):create_once(self.packet,self.op,self.api)
        self.assertEqual(self.readback()['role'],'TRANSPORT_FIXTURE_ONLY')
        self.assertEqual(self.api.calls,1)
    def test_pending_index_and_public_or_new_version_rejected(self):
        create_once(self.packet,self.op,self.api);files=self.api.files;self.api.files={}
        self.assertEqual(self.readback()['status'],'INDEX_PENDING_NO_GPU');self.api.files=files
        for value in [dict(private=False,version=1),dict(private=True,version=2)]:
            with self.assertRaises(ValueError):self.readback(lambda *args:value)
    def test_compression_and_interrupted_download(self):
        create_once(self.packet,self.op,self.api);self.api.fail_download=True
        with self.assertRaises(TimeoutError):self.readback()
        self.assertFalse((self.op/'readback/B1_PREDECESSOR_ACCEPTANCE.json').exists())
        self.api.zip=True;self.assertEqual(self.readback()['status'],'PRIVATE_VERSION1_INDEX_AND_BYTES_VERIFIED')
    def test_local_tamper_and_unknown_files_never_upload(self):
        (self.packet/'unexpected.txt').write_text('not allowed')
        with self.assertRaises(ValueError):create_once(self.packet,self.op,self.api)
        self.assertEqual(self.api.calls,0)
    def test_changed_remote_same_size_bytes_not_accepted(self):
        create_once(self.packet,self.op,self.api)
        self.api.files['state.pt']=b'x'*len(self.api.files['state.pt'])
        with self.assertRaisesRegex(ValueError,'bytes differ'):self.readback()
        self.assertFalse((self.op/'READBACK.json').exists())
    def test_provider_error_object_is_not_reported_as_creation_success(self):
        self.api.dataset_create_new=lambda *args,**kwargs:SimpleNamespace(to_dict=lambda:dict(status='error',error='fixture existing slug'))
        result=create_once(self.packet,self.op,self.api)
        self.assertEqual(result['status'],'CREATE_REJECTED_RECONCILE_NO_RETRY')
        self.assertEqual(read(self.op/'CREATE_RESPONSE.json')['status'],'error')
        with self.assertRaises(FileExistsError):create_once(self.packet,self.op,self.api)


class PackageTests(unittest.TestCase):
    def test_real_controller_binding_required_for_pair(self):
        fx=preparation_fixtures.PreparationTests('test_training_requires_real_predecessor_before_creating_output')
        fx.setUp();self.addCleanup(fx.doCleanups)
        receipt,capsule=fx.predecessor();prepared=fx.root/'prepared'
        prepare(fx.units[1]['id'],prepared,predecessor_receipt=receipt,capsule=capsule,controller=fx.controller)
        result=package(prepared,fx.controller,receipt.parent,fx.root/'packet')
        self.assertEqual(validate(fx.root/'packet'),result)
        self.assertEqual(result['role'],'ACCEPTED_B1_PREDECESSOR')
        capsule.write_bytes(b'changed')
        with self.assertRaises(ValueError):package(prepared,fx.controller,receipt.parent,fx.root/'changed')
        self.assertFalse((fx.root/'changed').exists())


if __name__=='__main__':unittest.main()
