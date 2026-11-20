"""Actual final-export producer with local synthetic tensor/Store fixtures only."""
from pathlib import Path
import shutil
import io
import tarfile
import unittest
from research.pusht_formal_act_20261024.tests import test_persistence
from research.pusht_formal_act_20261024.portable_unit.manifest import atomic,read,sha,digest
from research.pusht_formal_act_20261024.portable_unit.formal_identity import model_identity
from research.pusht_formal_act_20261024.portable_unit.export_final import export_final
from .final_archive import validate_provider,restore_checkpoint


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        f=test_persistence.PersistenceTests();f.setUp();self.addCleanup(f.doCleanups);self.root=f.root
        def asset(path):
            p=self.root/path;return dict(path=path,bytes=p.stat().st_size,sha256=sha(p))
        self.asset=asset
        for name in ('data.json','config.json','backbone.json'):atomic(self.root/name,{})
        item=dict(id='96_7101',dose=96,seed=7101)
        training=dict(contract_id='LOCAL_FIXTURE',experiment=dict(model_order=[item]),
            model_outputs={item['id']:dict(manifest='export/MODEL_MANIFEST.json')},source_sha256={},
            data_manifest_sha256=sha(self.root/'data.json'),config_sha256=sha(self.root/'config.json'),
            normalization_sha256=digest({}),selection_sha256='0'*64,native_environment_reference={'fixture':True},
            input_assets={'backbone.json':asset('backbone.json')},runtime={'backbone':'backbone.json'})
        identity=model_identity(training,item,{'fixture':True});_,receipt=f.capsule(5000,identity,{'fixture':True})
        atomic(f.run/'RUN.json',dict(identity=identity,item=item,mode_family='formal',training_contract_id='LOCAL_FIXTURE'))
        f.publisher.checkpoint(receipt,f.run/'RUN.json')
        atomic(f.run/'TERMINAL.json',dict(status='COMPLETE_FIXED_FINAL',step=5000,identity=identity,
            training_contract_id='LOCAL_FIXTURE',checkpoint=str(receipt)))
        export_final(f.run,self.root,training,f.publisher)
        meta=read(receipt)
        self.source=dict(manifest=asset('export/MODEL_MANIFEST.json'),provider=asset('export/CHECKPOINT_PROVIDER_REF.json'),
            receipt=asset('export/FINAL_COMMITTED.json'),checkpoint=dict(path='restored/checkpoint.pt',bytes=meta['bytes'],sha256=meta['sha256']),checkpoint_identity=identity)
        self.ref=read(self.root/'export/CHECKPOINT_PROVIDER_REF.json')

    def restore(self,get=None):
        return restore_checkpoint(self.root,self.source,self.ref,get or
            (lambda ref,path:shutil.copyfile(self.root/'export/final5000.tar',path)),self.root/'restore_work')

    def test_real_producer_archive_restores_capsule(self):
        result=self.restore()
        self.assertNotEqual(result['archive_sha256'],result['checkpoint_sha256'])
        self.assertEqual(sha(self.root/'restored/checkpoint.pt'),self.source['checkpoint']['sha256'])
        with self.assertRaises(FileExistsError):self.restore()

    def test_corrupt_download_never_installs_checkpoint(self):
        with self.assertRaisesRegex(ValueError,'TAR identity'):
            self.restore(lambda ref,path:path.write_bytes(b'not the archive'))
        self.assertFalse((self.root/'restored/checkpoint.pt').exists())

    def test_archive_hash_cannot_replace_capsule_hash(self):
        self.source['checkpoint']['sha256']=self.ref['sha256']
        with self.assertRaisesRegex(ValueError,'member identity'):
            validate_provider(self.root,self.source)

    def test_foreign_download_reference_refused_before_get(self):
        self.ref=dict(self.ref,file_id='OTHER_LOCAL_FIXTURE')
        with self.assertRaisesRegex(ValueError,'original TAR'):
            self.restore(lambda ref,path:self.fail('No GET allowed'))

    def changed_archive(self, change):
        original=self.root/'export/final5000.tar'
        replacement=self.root/'changed.tar'
        with tarfile.open(original) as src,tarfile.open(replacement,'w') as dst:
            for member in src.getmembers():
                data=src.extractfile(member).read()
                member,data=change(member,data)
                dst.addfile(member,io.BytesIO(data))
        self.ref=dict(self.ref,bytes=replacement.stat().st_size,sha256=sha(replacement))
        atomic(self.root/'changed_provider.json',self.ref)
        self.source['provider']=self.asset('changed_provider.json')
        model=read(self.root/'export/MODEL_MANIFEST.json')
        model['provider_ref_sha256']=self.source['provider']['sha256']
        atomic(self.root/'changed_model.json',model)
        self.source['manifest']=self.asset('changed_model.json')
        return lambda ref,path:shutil.copyfile(replacement,path)

    def test_symlink_member_refused_even_in_verified_archive(self):
        def change(member,data):
            if member.name=='RUN.json':
                member.type=tarfile.SYMTYPE;member.linkname='../outside';member.size=0;data=b''
            return member,data
        with self.assertRaisesRegex(ValueError,'regular original'):
            self.restore(self.changed_archive(change))
        self.assertFalse((self.root/'restored/checkpoint.pt').exists())

    def test_member_metadata_hash_checked_after_archive_hash(self):
        def change(member,data):
            if member.name=='RUN.json':
                data=b'{}';member.size=len(data)
            return member,data
        with self.assertRaisesRegex(ValueError,'Extracted original member'):
            self.restore(self.changed_archive(change))
        self.assertFalse((self.root/'restored/checkpoint.pt').exists())

    def test_path_traversal_member_refused(self):
        def change(member,data):
            if member.name=='RUN.json':member.name='../RUN.json'
            return member,data
        with self.assertRaisesRegex(ValueError,'regular original'):
            self.restore(self.changed_archive(change))


if __name__=='__main__':unittest.main()
