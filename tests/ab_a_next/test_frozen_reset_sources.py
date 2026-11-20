"""Packet/source integrity andimmutable CPU input versions;no simulator."""
import copy
import hashlib
import importlib
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import time
import unittest

TASK=Path(__file__).resolve().parents[2];sys.path.insert(0,str(TASK/'research/ab_a_next'))
m=importlib.import_module('frozen_reset_source_cpu');op=importlib.import_module('operate_cloud_audit')


class SourcePacketTests(unittest.TestCase):
    def setUp(self):self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.path=Path(self.temp.name)/'packet.tar'
    def make(self,names=None):
        rows=names or [('environment/src/reset.py',b'class PushT:\n    def reset(self,seed=None):return seed\n'),('environment/model/mesh.bin',b'synthetic-opaque-bytes')]
        manifest={'files':{}}
        with tarfile.open(self.path,'w:') as archive:
            for name,body in rows:
                member=tarfile.TarInfo(name);member.size=len(body);archive.addfile(member,io.BytesIO(body))
                manifest['files'][name]=dict(bytes=len(body),sha256=hashlib.sha256(body).hexdigest())
        body=self.path.read_bytes();packet=dict(bytes=len(body),sha256=hashlib.sha256(body).hexdigest());manifest['packet']=packet
        selected={name:pin for name,pin in manifest['files'].items() if name.endswith('.py')}
        return manifest,dict(packet=packet,selected=selected,manifest_sha256='a'*64,dataset_source='fixture/source/1')
    def test_exact_allmember_verification_preserves_source_without_import(self):
        manifest,pins=self.make();v=m.inspect(self.path,manifest,pins,time.monotonic()+10)
        self.assertEqual(v['verified_members'],2);self.assertFalse(v['imported_environment']);self.assertEqual(v['native_calls'],0)
        self.assertEqual(v['selected_sources']['environment/src/reset.py']['source_utf8'],'class PushT:\n    def reset(self,seed=None):return seed\n')
    def test_archive_or_member_hash_andmissing_member_are_refused(self):
        for kind in ('archive','member','missing'):
            manifest,pins=self.make()
            if kind=='archive':pins['packet']=dict(pins['packet'],sha256='0'*64)
            elif kind=='member':manifest['files']['environment/model/mesh.bin']['sha256']='0'*64
            else:manifest['files'].pop('environment/model/mesh.bin')
            with self.subTest(kind=kind),self.assertRaises(ValueError):m.inspect(self.path,manifest,pins,time.monotonic()+10)
    def test_traversal_andduplicate_sources_are_never_extracted(self):
        for names in [[('../escape.py',b'x=1\n')],[('same.py',b'x=1\n'),('same.py',b'x=1\n')]]:
            manifest,pins=self.make(names)
            with self.assertRaises(ValueError):m.inspect(self.path,manifest,pins,time.monotonic()+10)


class InputVersionTests(unittest.TestCase):
    def test_existing_cpu_jobs_need_no_dataset_andnewones_require_immutable_versions(self):
        self.assertEqual(op.dataset_sources({}),[])
        self.assertEqual(op.dataset_sources(dict(dataset_sources=['lotus30/existing-source/1'])),['lotus30/existing-source/1'])
        for value in ('bad',['owner/source'],['owner/source/latest'],['owner/../1'],[{}],['owner/source/1']*2):
            with self.subTest(value=value),self.assertRaises(ValueError):op.dataset_sources(dict(dataset_sources=value))


if __name__=='__main__':unittest.main()
