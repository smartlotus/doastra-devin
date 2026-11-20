"""Small offline checks; no native/provider execution or credential access."""
import hashlib
import json
from pathlib import Path
import tempfile
import time
import subprocess
import sys
import unittest
from unittest.mock import patch

from . import bootstrap as b
from . import package as p

REPORT = p.REPORT


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value))


class Tests(unittest.TestCase):
    def fresh(self):
        REPORT.mkdir(parents=True,exist_ok=True)
        return Path(tempfile.mkdtemp(prefix='fixture_',dir=REPORT))

    def test_real_packet_original_sources_and_seven_inputs(self):
        dest = self.fresh()/'packet_build'
        result = p.build(dest)
        self.assertLess(result['archive_bytes'],1024*1024)
        packet = dest/'packet'
        manifest = b.read(packet/'PACKET.json')['files']
        self.assertEqual(sum(k.startswith('inputs/') for k in manifest),7)
        for name,row in manifest.items():
            b.checked(packet/name,row)
            if name.endswith('.py'):
                compile((packet/name).read_bytes(),name,'exec')
        old = p.ROOT/'research/can_kaggle_20261026/runtime011_cloud'
        for row in b.read(old/'SOURCE_SHA256.json')['files']:
            self.assertEqual((packet/'source'/b.PREFIX/row['path']).read_bytes(),(old/row['path']).read_bytes())
        candidate=b.read(packet/'CONTRACT_CANDIDATE.json')
        b.successor.validate(b.read(packet/'PARENT_REFERENCE.json'),candidate)
        self.assertFalse(candidate['successor_binding']['reopens_parent'])

    def test_new_grant_and_release_identity_required(self):
        contract=dict(endpoint='fixture-session',hard_deadline_epoch=100,
            resource_grant_sha256='a'*64,release_trigger_epoch=90)
        grant=dict(job=b.successor.JOB,endpoint='fixture-session',max_allocations=1,
                   native_seconds_cap=605,expires_at_epoch=110)
        b.validate_grant(grant,contract,'a'*64)
        with self.assertRaises(ValueError): b.validate_grant(grant,contract,'b'*64)
        with self.assertRaises(ValueError): b.validate_release(True,contract,'a'*64)
        receipt=dict(status='EXACT_SESSION_EXTERNAL_OWNER_BOUND',endpoint='fixture-session',
            contract_sha256='a'*64,release_trigger_epoch=90,hard_deadline_epoch=100,
            evidence_reference='SYNTHETIC_ONLY',external_owner_id='fixture-owner',
            submission_id='fixture-submission',submission_version='1')
        b.validate_release(receipt,contract,'a'*64)
        with self.assertRaises(ValueError): b.validate_release(receipt,contract,'a'*64,request=True)
        request=dict(receipt,status='EXACT_SESSION_CLOSEOUT_REQUEST_ACCEPTED')
        b.validate_release(request,contract,'a'*64,request=True,binding=receipt)
        with self.assertRaises(ValueError):
            b.validate_release(dict(request,submission_version='2'),contract,'a'*64,request=True,binding=receipt)
        with self.assertRaises(ValueError):
            b.validate_release(dict(request,status='EXACT_SESSION_RELEASE_VERIFIED'),contract,'a'*64,request=True)

    def test_packet_imports_without_checkout_or_site_packages(self):
        dest=self.fresh()/'isolated'
        p.build(dest)
        source=dest/'packet/source'
        code=('import sys;sys.path.insert(0,sys.argv[1]);'
              'from research.can_kaggle_20261026.cloud026 import bootstrap;'
              'assert bootstrap.successor.JOB == "CAN_RESET_SUCCESSOR_20261028_001";'
              'print("ISOLATED_PACKET_IMPORT_PASS")')
        result=subprocess.run([sys.executable,'-I','-S','-B','-c',code,str(source)],
            cwd=dest,capture_output=True,text=True,timeout=15)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertIn('ISOLATED_PACKET_IMPORT_PASS',result.stdout)

    def test_storage_probe_uses_unique_payload_not_old_generation(self):
        generations=[]
        class Drive:
            parent_id='synthetic'
            def __init__(self,*a): pass
            def bind(self,deadline): return dict(parent_id='synthetic')
            def put(self,path,generation,deadline):
                generations.append(generation)
                return dict(tier=b.PROVIDER_TIER,provider_readback=True,sha256=b.sha(path),
                    bytes=path.stat().st_size,parent_id=self.parent_id)
        contract=dict(endpoint='synthetic',restore_deadline_epoch=1)
        with patch.object(b,'PublicDrive',Drive):
            for _ in range(2):
                base=self.fresh()
                proof=b.fresh_storage_probe(base,contract,'a'*64)
                self.assertEqual(proof['contract_sha256'],'a'*64)
        self.assertEqual(len(set(generations)),2)
        self.assertTrue(all(g.startswith('can026-probe-') for g in generations))

    def test_disk_restore_receipt_and_actual_bytes_rechecked(self):
        base=self.fresh();restored=base/'restored';work=restored/'restore/work'
        site=work/'venv/lib/python3.13/site-packages';site.mkdir(parents=True)
        (work/'venv/bin').mkdir();(work/'venv/bin/python').write_bytes(b'fixture-interpreter')
        metadata=site/'sample-1.0.dist-info';metadata.mkdir()
        (metadata/'METADATA').write_text('Metadata-Version: 2.1\nName: sample\nVersion: 1.0\n')
        (site/'verified.py').write_text('# fixture')
        packages={'sample':'1.0'}
        save(work/'environment/run/WHEEL_LOCK.json',dict(installed=packages))
        libraries={};mapping={}
        for i in range(18):
            path=base/f'lib{i}';path.write_bytes(str(i).encode())
            libraries[str(i)]=dict(bytes=path.stat().st_size,sha256=b.sha(path));mapping[str(i)]=str(path)
        inputs={}
        for i in range(7):
            name=f'input{i}'
            for root in (base/'inputs',work/'inputs'):
                root.mkdir(parents=True,exist_ok=True);(root/name).write_bytes(bytes([i]))
            inputs[name]=dict(bytes=1,sha256=b.sha(base/'inputs'/name))
        contract=dict(installed_source_files={'verified.py':b.sha(site/'verified.py')},input_files=inputs)
        save(base/'source'/b.PREFIX/'ASSETS.json',dict(libraries=libraries,archive={'sha256':'f'*64}))
        acceptance=restored/'reports/ACCEPTANCE.json'
        save(acceptance,dict(status='LOCAL_CPU_RESTORE_PASS_NO_SCIENCE_ADMISSION',packages=packages,library_map=mapping))
        save(restored/'reports/COMPLETE.json',dict(status='CPU_RESTORE_ONLY_NOT_NATIVE_QUALIFICATION',acceptance_sha256=b.sha(acceptance)))
        result=b.verify_restored(base,restored,contract,Path(__file__))
        self.assertEqual(result,work/'venv/bin/python')
        (base/'lib1').write_bytes(b'corrupt')
        with self.assertRaises(ValueError): b.verify_restored(base,restored,contract,Path(__file__))

    def test_prepare_ambiguous_receipt_still_calls_closeout(self):
        base=self.fresh();bundle=base/'bundle';p.build(bundle)
        packet=bundle/'packet'
        contract=b.read(packet/'CONTRACT_CANDIDATE.json');now=time.time()
        contract.update(endpoint='SYNTHETIC_SESSION',restore_deadline_epoch=now+30,
            stop_new_native_epoch=now+60,sync_deadline_epoch=now+90,
            release_trigger_epoch=now+100,hard_deadline_epoch=now+110)
        grant=base/'grant.json'
        save(grant,dict(job=b.successor.JOB,endpoint=contract['endpoint'],max_allocations=1,
            native_seconds_cap=605,expires_at_epoch=now+120))
        contract['resource_grant_sha256']=b.sha(grant)
        cp=base/'contract.json';save(cp,contract)
        config=base/'config.json';save(config,dict(output='/kaggle/working/can_cloud026_environment'))
        calls=[]
        class Release:
            def prepare(self,**kw): calls.append('prepare');return {'status':'AMBIGUOUS'}
            def request_closeout(self,**kw):
                calls.append(kw['outcome']['status'])
                return dict(status='EXACT_SESSION_CLOSEOUT_REQUEST_ACCEPTED',endpoint=contract['endpoint'],
                    contract_sha256=b.sha(cp),release_trigger_epoch=contract['release_trigger_epoch'],
                    hard_deadline_epoch=contract['hard_deadline_epoch'],evidence_reference='SYNTHETIC_ONLY',
                    external_owner_id='fixture-owner',submission_id='fixture-submission',submission_version='1')
        original=Path.is_relative_to
        def mounted(path,*other):
            return True if other==('/kaggle/input',) else original(path,*other)
        with patch.object(b,'BASE',base/'run'),patch.object(b.sys,'platform','linux'), \
             patch.object(b.owned,'descendants',return_value={}),patch.object(Path,'is_relative_to',mounted), \
             patch.object(b.ctypes,'CDLL') as libc:
            libc.return_value.prctl.return_value=0
            with self.assertRaises(ValueError):
                b.execute(packet=packet,packet_sha256=b.sha(packet/'PACKET.json'),
                    contract_path=cp,contract_sha256=b.sha(cp),grant_path=grant,grant_sha256=b.sha(grant),
                    restore_config_path=config,restore_config_sha256=b.sha(config),api=None,
                    release_controller=Release(),exit_deadline_epoch=now+70)
        self.assertEqual(calls,['prepare','BOOTSTRAP_FAILED'])
        self.assertTrue((base/'run/BOOTSTRAP_FAILURE026.json').exists())
        self.assertTrue((base/'run/CLOSEOUT_REQUEST026.json').exists())
        self.assertEqual(b.read(base/'run/RESOURCE_RELEASE_PENDING026.json')['status'],'RESOURCE_RELEASE_PENDING')
        self.assertFalse((base/'run/RELEASE_VERIFIED.json').exists())


if __name__=='__main__': unittest.main(verbosity=2)
