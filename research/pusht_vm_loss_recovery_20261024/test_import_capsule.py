import copy
import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from .import_capsule import import_original


class ImportTests(unittest.TestCase):
    def setUp(self):
        directory=Path(__file__).resolve().parents[2]/'.runtime/vm_loss_tests';directory.mkdir(parents=True,exist_ok=True)
        self.tmp=tempfile.TemporaryDirectory(dir=directory);self.addCleanup(self.tmp.cleanup);self.base=Path(self.tmp.name)
        self.raw=b'local-test-capsule-not-a-model'
        receipt=dict(schema='doastra.round2.checkpoint.v1',step=250,identity='original',status='COMMITTED',object='g_000250_fixture.pt',
                     bytes=len(self.raw),sha256=hashlib.sha256(self.raw).hexdigest())
        run=dict(item=dict(id='96_7101',dose=96,seed=7101),identity='original',training_contract_id='contract',mode_family='formal')
        self.metadata={name:json.dumps(value).encode() for name,value in [('FINAL_COMMITTED.json',receipt),('RUN.json',run)]}
        self.archive=self.base/'archive.tar';self.target=self.base/'run'
        with tarfile.open(self.archive,'w') as archive:
            for name,raw in dict(self.metadata,**{'g_000250_fixture.pt':self.raw}).items():
                member=tarfile.TarInfo(name);member.size=len(raw);archive.addfile(member,io.BytesIO(raw))
        reference=dict(file_id='fixture',bytes=self.archive.stat().st_size,sha256=hashlib.sha256(self.archive.read_bytes()).hexdigest())
        hashes={name:hashlib.sha256(raw).hexdigest() for name,raw in self.metadata.items()}
        self.binding=dict(reference=reference,expected=dict(metadata_sha256=hashes,producer_boot_id='producer',training_contract_id='contract'),original_absence={'fixture':True})
        self.acceptance=dict(status='ACT_LOSS_INDEPENDENT_CAPSULE_READBACK_RELEASED',release={'status':'RELEASE_CONFIRMED'},audit=dict(status='ACT_ORIGINAL_STEP250_FULL_SHA_PASS_NOT_RESTORED',original_absence=self.binding['original_absence'],audit=dict(reference,metadata_sha256=hashes,producer_boot_id='producer',verifier_boot_id='verifier')))

    def call(self):return import_original(self.archive,self.target,self.binding,self.acceptance,self.metadata)

    def test_original_metadata_preserved_and_no_pause_synthesized(self):
        result=self.call()
        self.assertEqual((self.target/'RUN.json').read_bytes(),self.metadata['RUN.json'])
        self.assertEqual(Path(result['checkpoint']).read_bytes(),self.metadata['FINAL_COMMITTED.json'])
        self.assertFalse((self.target/'STATUS.json').exists())
        self.assertFalse(result['original_release_confirmed'])
        from research.pusht_formal_act_20261024.portable_unit.provider_persistence import Publisher
        self.assertEqual(Publisher(None,{}).offload_cache(self.target/'checkpoints'),0)
        with self.assertRaises(FileExistsError):self.call()

    def test_full_archive_drift_rejected_before_import(self):
        with self.archive.open('ab') as stream:stream.write(b'changed')
        with self.assertRaises(ValueError):self.call()
        self.assertFalse(self.target.exists())

    def test_metadata_and_unreleased_audit_rejected(self):
        original=self.metadata['RUN.json'];self.metadata['RUN.json']=original+b' '
        with self.assertRaises(ValueError):self.call()
        self.metadata['RUN.json']=original;self.acceptance['release']['status']='UNKNOWN'
        with self.assertRaises(ValueError):self.call()

    def test_internal_capsule_sha_checked_independently(self):
        data=json.loads(self.metadata['FINAL_COMMITTED.json']);data['sha256']='0'*64
        self.metadata['FINAL_COMMITTED.json']=json.dumps(data).encode()
        # Rebuild a correctly hashed archive containing an incorrect inner checksum.
        with tarfile.open(self.archive,'w') as archive:
            for name,raw in dict(self.metadata,**{'g_000250_fixture.pt':self.raw}).items():
                member=tarfile.TarInfo(name);member.size=len(raw);archive.addfile(member,io.BytesIO(raw))
        digest=hashlib.sha256(self.archive.read_bytes()).hexdigest()
        self.binding['reference']['sha256']=digest;self.acceptance['audit']['audit']['sha256']=digest
        h=hashlib.sha256(self.metadata['FINAL_COMMITTED.json']).hexdigest()
        self.binding['expected']['metadata_sha256']['FINAL_COMMITTED.json']=h
        with self.assertRaises(ValueError):self.call()
        self.assertFalse((self.target/'VM_LOSS_IMPORT.json').exists())
