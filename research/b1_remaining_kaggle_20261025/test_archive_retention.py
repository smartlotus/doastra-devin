import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from research.b1_remaining_kaggle_20261025 import archive_retention as ar


class API:
    def __init__(self,data):self.data=data;self.provider=None;self.bad_id=False;self.short=False
    def metadata(self,file_id):
        p=self.provider
        return dict(id='different-id' if self.bad_id else file_id,parents=[ar.PARENT],size=len(self.data),
                    name=p['generation']+'-'+p['sha256'],appProperties=dict(doastra_line='b1',sha256=p['sha256']))
    def verify_bytes(self,file_id,expected,size,output=None):
        if output:output.write(self.data[:-1] if self.short else self.data)
        return len(self.data)-1 if self.short else len(self.data)


class Store:
    def __init__(self,api):self.api=api;self.puts=0;self.fail=False
    def bind_namespace(self,*args):pass
    def put(self,source,line,generation,expected,size):
        self.puts+=1
        provider=dict(file_id='stable-id',parent_id=ar.PARENT,line=line,generation=generation,
                      sha256=expected,bytes=size,tier=ar.TIER)
        self.api.provider=provider
        folder=self.private/'uploads';folder.mkdir(parents=True)
        journal=dict(file_id='stable-id',line=line,generation=generation,parent=ar.PARENT,
                     sha256=expected,bytes=size,status='CHUNK_IN_FLIGHT' if self.fail else 'COMMITTED')
        if not self.fail:journal['receipt']=provider
        (folder/('b1-'+generation+'.json')).write_text(json.dumps(journal))
        if self.fail:raise TimeoutError('ambiguous transport')
        return provider


class RetentionTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=ar.ROOT/'.runtime');self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        archive=self.root/'archive.tar';data=b'original accepted full state'
        with tarfile.open(archive,'w') as stream:
            member=tarfile.TarInfo('result/state.pt');member.size=len(data);stream.addfile(member,io.BytesIO(data))
        manifest=self.root/'ARCHIVE.json';manifest.write_text(json.dumps(dict(members={'result/state.pt':hashlib.sha256(data).hexdigest()})))
        self.b=dict(index=2,unit_id='dose30_seed886102/step2000',archive='archive.tar',
                    sha256=ar.sha(archive),bytes=archive.stat().st_size,parent_id=ar.PARENT,
                    archive_manifest='ARCHIVE.json',archive_manifest_sha256=ar.sha(manifest),
                    source_acceptance_sha256='a'*64,original_provider=dict(kernel_id=42,version=1),
                    release_sha256='b'*64,runtime_revision_sha256='c'*64)
        self.api=API(archive.read_bytes());self.store=Store(self.api)
        self.bind_patch=patch.object(ar,'binding',return_value=self.b);self.bind_patch.start();self.addCleanup(self.bind_patch.stop)

    def backup(self):return ar.backup(2,self.store,self.root)

    def test_backup_one_put_and_idempotent_verified_read(self):
        first=self.backup();second=self.backup()
        self.assertEqual(first,second);self.assertEqual(self.store.puts,1)

    def test_ambiguous_put_never_replays_and_reconciles_same_id(self):
        self.store.fail=True
        with self.assertRaises(TimeoutError):self.backup()
        with self.assertRaises(ValueError):self.backup()
        saved=ar.reconcile(2,self.api,self.root)
        self.assertEqual(saved['provider']['file_id'],'stable-id')
        self.assertEqual(self.store.puts,1)
        self.assertEqual(ar.reconcile(2,self.api,self.root),saved)

    def test_wrong_file_id_refused(self):
        self.backup();self.api.bad_id=True
        with self.assertRaises(ValueError):ar.reconcile(2,self.api,self.root)

    def test_restore_atomic_member_verified_no_optimizer(self):
        self.backup();dest=self.root/ar.RESTORES/'fixture'
        result=ar.restore(2,dest,self.api,self.root)
        self.assertEqual(result['member_count'],1);self.assertEqual(result['new_optimizer_updates'],0)
        self.assertEqual(ar.sha(dest/'RESULTS.tar'),self.b['sha256'])
        self.assertFalse((dest/'RESULTS.tar.partial').exists())
        with self.assertRaises(FileExistsError):ar.restore(2,dest,self.api,self.root)

    def test_incomplete_restore_retains_partial_no_final(self):
        self.backup();self.api.short=True;dest=self.root/ar.RESTORES/'partial'
        with self.assertRaises(ValueError):ar.restore(2,dest,self.api,self.root)
        self.assertTrue((dest/'RESULTS.tar.partial').exists());self.assertFalse((dest/'RESULTS.tar').exists())

    def test_low_space_refused_before_directory(self):
        self.backup();dest=self.root/ar.RESTORES/'low'
        with patch.object(ar.shutil,'disk_usage',return_value=type('Space',(),{'free':0})()):
            with self.assertRaises(ValueError):ar.restore(2,dest,self.api,self.root)
        self.assertFalse(dest.exists())

    def test_unsafe_restore_scope_and_windows_mapping(self):
        self.backup()
        with self.assertRaises(ValueError):ar.restore(2,self.root/'other',self.api,self.root)
        with self.assertRaises(ValueError):ar.local_path('C:/Users/28389/Desktop/doastra/file',self.root)
        with self.assertRaises(ValueError):ar.local_path('../escape',self.root)
        self.assertEqual(ar.local_path('C:/Users/28389/Desktop/doastraforgpt/.runtime/x'),ar.ROOT/'.runtime/x')

    def test_generation_and_hash_mismatch_refused(self):
        saved=self.backup();provider=dict(saved['provider']);provider['generation']='other-generation'
        with self.assertRaises(ValueError):ar.provider_valid(provider,self.b,ar.generation(self.b))
        provider=dict(saved['provider']);provider['sha256']='0'*64
        with self.assertRaises(ValueError):ar.provider_valid(provider,self.b,ar.generation(self.b))

    def test_legacy_adoption_checks_original_journal_and_does_not_put(self):
        b=dict(self.b,index=1);self.bind_patch.stop()
        with patch.object(ar,'binding',return_value=b):
            generation='legacy-original-generation'
            provider=dict(file_id='legacy-id',parent_id=ar.PARENT,line='b1',generation=generation,
                          sha256=b['sha256'],bytes=b['bytes'],tier=ar.TIER)
            self.api.provider=provider
            report=self.root/ar.LEGACY;report.parent.mkdir(parents=True)
            report.write_text(json.dumps(dict(status='DRIVE_ARCHIVE_FULL_BYTE_READBACK_VERIFIED',provider=provider,
                 source_acceptance_sha256=b['source_acceptance_sha256'],original_provider=b['original_provider'])))
            attempt=self.root/ar.LEGACY_ATTEMPT;(attempt/'private/uploads').mkdir(parents=True)
            (attempt/'INTENT.json').write_text(json.dumps(dict(source=b['archive'],receipt_sha256=b['source_acceptance_sha256'],generation=generation)))
            journal=attempt/'private/uploads'/('b1-'+generation+'.json')
            journal.write_text(json.dumps(dict(status='COMMITTED',receipt=provider,file_id='legacy-id')))
            result=ar.backup(1,self.store,self.root)
            self.assertTrue(result['imported_legacy']);self.assertEqual(self.store.puts,0)
            journal.write_text(json.dumps(dict(status='COMMITTED',receipt=provider,file_id='wrong-id')))
            with self.assertRaises(ValueError):ar.backup(1,self.store,self.root)


if __name__=='__main__':unittest.main()
