import io,json,tarfile,tempfile,unittest
from pathlib import Path
from .host import accept,validate_archive,ROOT
from .prepare import pack

class HostTests(unittest.TestCase):
 def setUp(self):
  folder=ROOT/'reports/b1_remaining_kaggle_20261025/paired_evaluation001/job_prepare003'
  self.temp=tempfile.TemporaryDirectory(dir=folder);self.addCleanup(self.temp.cleanup);self.base=Path(self.temp.name)
  self.context=dict(task_id='B1-PAIRED-EVAL-20261027',owner_thread='test',endpoint='fixture',notebook_uuid='fixture',source_packet_sha256='s'*64)
  self.owner=dict(pid=123,start_ticks=456,boot_id='boot',process_group=123)
  self.end=dict(child={k:v for k,v in self.owner.items() if k!='process_group'},stdout_closed=True,process_group_empty=True,owned_descendants_empty=True,exit_code=2)
  self.ref=dict(tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK',file_id='fixture',parent_id='1CnEC9iU0jTBs3N4kvNfa7PUC-SujCSTh',line='b1',bytes=100,sha256='a'*64)
  self.final=dict(self.context,status='B1_EVALUATION_CLOSED_PROVIDER_FAILURE',child_owner=self.owner,child_exit=self.end,provider=self.ref)
 def test_closed_failure_receipt(self):self.assertEqual(accept(self.final,self.owner,self.end,self.context),self.ref)
 def test_no_receipt_rejected(self):
  self.final['provider']=None
  with self.assertRaises(ValueError):accept(self.final,self.owner,self.end,self.context)
 def test_open_descendant_rejected(self):
  self.end['owned_descendants_empty']=False
  with self.assertRaises(ValueError):accept(self.final,self.owner,self.end,self.context)
 def test_foreign_owner_rejected(self):
  self.final['owner_thread']='foreign'
  with self.assertRaises(ValueError):accept(self.final,self.owner,self.end,self.context)
 def test_actual_failure_archive(self):
  value=dict(self.context,packet_index_sha256='index',child_owner=self.owner,child_exit=self.end)
  raw=json.dumps(value).encode();path=self.base/'result.tar'
  with tarfile.open(path,'w') as t:
   m=tarfile.TarInfo('CLOSED_FAILURE.json');m.size=len(raw);t.addfile(m,io.BytesIO(raw))
  self.assertEqual(validate_archive(path,'index',self.final)['status'],'CLOSED_FAILURE_PRESERVED_NO_REPLAY')
  with self.assertRaises(ValueError):validate_archive(path,'wrong',self.final)
 def test_transport_materializes_hardlinks(self):
  import os
  folder=self.base/'inputs';folder.mkdir();(folder/'a').write_bytes(b'actual')
  os.link(folder/'a',folder/'b');packet=self.base/'packet.tar';pack(folder,packet)
  with tarfile.open(packet) as t:self.assertTrue(all(m.isfile() for m in t))
if __name__=='__main__':unittest.main()
