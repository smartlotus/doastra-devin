import copy
from pathlib import Path
import unittest
from .host_support import validate_packet,wrapper_path
from .assemble import ROOT
from research.pusht_act_pool_20261021.portable_unit.manifest import read,sha

class HostBindingTests(unittest.TestCase):
    def setUp(self):
        stage=ROOT/'.runtime/mx_formal_archive_20261024/actual_inputs003'
        prepared='.runtime/mx_formal_archive_20261024/packet003/PREPARED.json'
        p=read(ROOT/prepared);wrapper=ROOT/'research/mx_formal_archive_20261024/cloud_entry.py'
        self.b=dict(local_package_root=str(stage),prepared_path=prepared,contract_path='MX_CONTRACT.json',
            contract_sha256=p['contract_sha256'],input_materialization='CLOUD_VERIFIED_INPUTS',
            input_downloads=read(stage/'INPUT_DOWNLOADS.json'),references={'package':dict(bytes=p['source_packet_bytes'],sha256=p['source_packet_sha256'])},
            cloud_wrapper=dict(path=wrapper.relative_to(ROOT).as_posix(),bytes=wrapper.stat().st_size,sha256=sha(wrapper)))
    def test_actual_packet_and_uploaded_wrapper_match(self):
        self.assertEqual(validate_packet(ROOT,self.b)['total_updates'],500)
        self.assertEqual(wrapper_path(ROOT,self.b).name,'cloud_entry.py')
    def test_old_wrapper_refused_even_with_its_actual_hash(self):
        p=ROOT/'research/act_time_mix_20261021/formal_v1/cloud_entry.py'
        self.b['cloud_wrapper']=dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,sha256=sha(p))
        with self.assertRaisesRegex(ValueError,'packet wrapper'):wrapper_path(ROOT,self.b)
    def test_old_unbound_contract_path_refused(self):
        self.b['contract_path']='plans/act_time_mix_20261021/FORMAL_V1.json'
        with self.assertRaisesRegex(ValueError,'frozen full'):validate_packet(ROOT,self.b)
    def test_foreign_package_refused(self):
        self.b['references']['package']['sha256']='0'*64
        with self.assertRaisesRegex(ValueError,'Published packet'):validate_packet(ROOT,self.b)
    def test_current_owner_registration_validates_without_grant(self):
        from . import access_producer as producer
        from .access_host import PRODUCER_SHA
        r=dict(line='mx01',owner_thread=producer.OWNER_THREAD,namespace_parent_id=producer.ENV_ID,
            namespace_manifest_sha256=producer.NAMESPACE_SHA,producer_sha256=PRODUCER_SHA,
            scope_id='MX-FORMAL-ACTUAL-20261024',owner_private_active_path='.runtime/mx_formal_actual_20261024/private/access.json',
            binding_state='BOUND',execution_contract_sha256=self.b['contract_sha256'],
            data_manifest_sha256=read(Path(self.b['local_package_root'])/'MX_CONTRACT.json')['data']['sha256'],
            model_manifest_sha256=read(Path(self.b['local_package_root'])/'MX_CONTRACT.json')['initial_model']['manifest']['sha256'])
        self.assertTrue(producer.validate_registration(r)['ready'])
        r['owner_thread']='01a15f00-70bc-78e2-a595-8e064a81be57'
        with self.assertRaisesRegex(ValueError,'owner identity'):producer.validate_registration(r)

if __name__=='__main__':unittest.main()
