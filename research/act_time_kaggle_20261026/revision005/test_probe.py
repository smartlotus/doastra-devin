"""No provider or credential reads; all runtime values below are synthetic."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import unittest
import uuid
from unittest.mock import patch
from research.act_time_20261021.formal_contract import digest
from research.act_time_kaggle_20261026.revision005.host import ROOT,prepare,check
from research.act_time_kaggle_20261026.revision005 import host as host_module
from research.act_time_kaggle_20261026.revision005.probe import (
    PARENT,ZERO,ROUNDS,PRIVATE_INPUT,verify_namespace_owner,accept,validate_config,
)


class ProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base=ROOT/'reports/act_time_kaggle_20261026/revision005/offline_fixtures'/uuid.uuid4().hex
        cls.prepared=prepare(cls.base)
        cls.config=json.loads((cls.base/'CONFIG.json').read_text())

    def test_packet_no_credential_members_and_cold_import(self):
        bundle=json.loads((self.base/'input/source_bundle.json').read_text())
        self.assertNotIn('access.json',bundle['files'])
        self.assertEqual(set(p.name for p in (self.base/'input').iterdir()),{'source_bundle.json','dataset-metadata.json'})
        stage=self.base/'cold_source';stage.mkdir()
        for name,body in bundle['files'].items():
            path=stage/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(body.encode())
        code="import sys;sys.path.insert(0,sys.argv[1]);import research.act_time_kaggle_20261026.revision005.probe;assert 'torch' not in sys.modules;print('COLD_IMPORT_NO_SCIENCE')"
        result=subprocess.run([sys.executable,'-B','-I','-c',code,str(stage)],capture_output=True,text=True,timeout=30)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertIn('COLD_IMPORT_NO_SCIENCE',result.stdout)

    def test_exact_cpu_scope_and_fixed_private_path(self):
        self.assertEqual(self.config['private_input'],PRIVATE_INPUT)
        validate_config(self.config)
        for key,value in [('wall_seconds',601),('required_seconds',120),('retry',True)]:
            candidate=copy.deepcopy(self.config);candidate[key]=value
            with self.assertRaises(ValueError):validate_config(candidate)
        self.assertEqual(check(self.base)['source_sha256'],self.prepared['source_sha256'])

    def test_namespace_owner_hard_gate(self):
        class Reply:
            def json(self):return dict(id=PARENT,ownedByMe=False,mimeType='application/vnd.google-apps.folder',appProperties={'doastra_line':'act_time'})
            def close(self):pass
        class API:
            def request(self,*args,**kwargs):return Reply()
        namespace=dict(parent_id=PARENT,line='act_time',schema='doastra.drive.namespace.v1')
        with self.assertRaisesRegex(ValueError,'owner'):verify_namespace_owner(API(),namespace)

    def synthetic_results(self):
        rows=[dict(request_id=f'{i:03d}-'+digest(unit)[:16],slot_sha256='1'*64,expires_at_epoch=1,
                provider_probe=dict(tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK',parent_id=PARENT,file_id='SYNTHETIC'))
              for i,unit in enumerate(ROUNDS,1)]
        worker=dict(schema='acttime.cpu-boundary-result005.v1',status='CPU_TWO_ROUND_HANDSHAKE_PASS_HOST_CONFIRMATION_REQUIRED',
            launch_nonce=self.config['launch_nonce'],config_sha256=self.prepared['config_sha256'],kernel_ref=self.config['kernel_ref'],
            rounds=rows,os_boot_sha256='2'*64,namespace_owner=dict(parent_id=PARENT,owned_by_authenticated_account=True),
            elapsed_seconds=20,private_permissions_verified=True,**ZERO)
        host=dict(status='HOST_TWO_ROUND_COMPLETE',launch_nonce=self.config['launch_nonce'],rounds=[dict(request_id=r['request_id'],status='HOST_COMPLETE') for r in rows],**ZERO)
        return worker,host

    def test_acceptance_needs_two_sides_same_boot_zero_science(self):
        worker,host=self.synthetic_results()
        self.assertIn('NOT_SCIENTIFIC',accept(worker,host,self.config)['status'])
        for field,value in [('model_calls',1),('launch_nonce','FOREIGN'),('elapsed_seconds',601)]:
            wrong=copy.deepcopy(worker);wrong[field]=value
            with self.assertRaises(ValueError):accept(wrong,host,self.config)
        host['rounds'].pop()
        with self.assertRaises(ValueError):accept(worker,host,self.config)

    def test_output_whitelist_rejects_secret_or_extra_payload(self):
        worker,host=self.synthetic_results();worker['access_token']='SYNTHETIC'
        with self.assertRaisesRegex(ValueError,'whitelist'):accept(worker,host,self.config)
        worker.pop('access_token');worker['rounds'][0]['provider_probe']['secret']='SYNTHETIC'
        with self.assertRaises(ValueError):accept(worker,host,self.config)

    def test_notebook_only_uses_tmp_for_extraction(self):
        notebook=json.loads((self.base/'notebook.ipynb').read_text())
        source=''.join(notebook['cells'][0]['source'])
        compile(source,'offline-notebook','exec')
        self.assertIn('/tmp/acttime-code005-',source)
        self.assertNotIn('/kaggle/working',source)
        self.assertNotIn('access_token',source)

    def test_host_nonce_claim_rejects_other_private_and_other_base(self):
        sandbox=self.base/'claim_fixture';sandbox.mkdir()
        first=sandbox/'first';second=sandbox/'second'
        for base in (first,second):
            base.mkdir();(base/'CONFIG.json').write_text(json.dumps(self.config))
        with patch.object(host_module,'ROOT',sandbox):
            host_module.claim_host(first,sandbox/'private1',sandbox/'guard')
            with self.assertRaises(FileExistsError):host_module.claim_host(first,sandbox/'private2',sandbox/'guard')
            with self.assertRaises(FileExistsError):host_module.claim_host(second,sandbox/'private3',sandbox/'guard')

    def test_supervisor_terminates_only_its_exact_timed_out_child(self):
        folder=self.base/'supervisor_fixture';folder.mkdir()
        result=host_module.supervise([sys.executable,'-B','-c','import time;time.sleep(30)'],folder,.1)
        self.assertEqual(result['status'],'HOST_DEADLINE_UNKNOWN_NO_REPLAY')
        self.assertNotEqual(result['exit_code'],0)


if __name__=='__main__':unittest.main()

