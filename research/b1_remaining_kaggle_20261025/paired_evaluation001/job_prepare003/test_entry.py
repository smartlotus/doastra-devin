import json,tempfile,unittest
from pathlib import Path
from .entry import validate_runtime,verify_packet,sha

class RuntimeTests(unittest.TestCase):
 def setUp(self):
  root=Path(__file__).resolve().parents[4]/'reports/b1_remaining_kaggle_20261025/paired_evaluation001/job_prepare003'
  self.tmp=tempfile.TemporaryDirectory(dir=root);self.addCleanup(self.tmp.cleanup)
  self.base=Path(self.tmp.name);(self.base/'private').mkdir()
  self.python=self.base/'python';self.python.write_text('isolated test fixture, never executed')
  self.provider={'task_id':'test','owner_thread':'test-owner'}
  self.runtime=dict(boot_id='testboot',endpoint='testendpoint',python=str(self.python),provider_started_epoch=900,
   provider_lease_deadline_epoch=34850,provider_kind='colab',exchange_base=str(self.base),
   max_small_archive_bytes=100,max_result_archive_bytes=1000,min_free_bytes=1000)
  self.config=dict(self.provider,endpoint='testendpoint',provider_lease_deadline_epoch=34850)
  (self.base/'JOB_CONFIG.json').write_text(json.dumps(self.config))
  self.access=dict(access_token='FIXTURE_NOT_CREDENTIAL',expires_at_epoch=4000,scopes=['fixture'])
  (self.base/'private/access.json').write_text(json.dumps(self.access))
 def check(self):return validate_runtime(self.runtime,self.provider,1000,'testboot',self.python)
 def test_original_colab_interface(self):self.assertEqual(self.check(),self.config)
 def test_kaggle_short_access_rejected(self):
  self.runtime['provider_kind']='kaggle'
  with self.assertRaisesRegex(ValueError,'Kaggle'):self.check()
 def test_wrong_boot(self):
  self.runtime['boot_id']='wrong'
  with self.assertRaisesRegex(ValueError,'boot'):self.check()
 def test_insufficient_provider(self):
  self.runtime['provider_lease_deadline_epoch']=2000
  with self.assertRaisesRegex(ValueError,'provider time'):self.check()
 def test_foreign_task(self):
  self.provider['task_id']='different'
  with self.assertRaisesRegex(ValueError,'task/owner'):self.check()
 def test_nan_deadline(self):
  self.runtime['provider_lease_deadline_epoch']=float('nan')
  with self.assertRaisesRegex(ValueError,'finite'):self.check()
 def test_member_tamper(self):
  (self.base/'asset').write_bytes(b'original')
  (self.base/'PACKET_INDEX.json').write_text(json.dumps({'files':{'asset':{'bytes':8,'sha256':sha(self.base/'asset')}}}))
  index=sha(self.base/'PACKET_INDEX.json');verify_packet(self.base,index)
  (self.base/'asset').write_bytes(b'tampered')
  with self.assertRaisesRegex(ValueError,'member'):verify_packet(self.base,index)
if __name__=='__main__':unittest.main()
