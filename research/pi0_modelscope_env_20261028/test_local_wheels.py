import hashlib,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from research.pi0_modelscope_env_20261028 import cached_install as c
class LocalTests(unittest.TestCase):
 def report(self):
  remote=dict(metadata=dict(name='remote',version='1'),download_info=dict(url='https://example.org/remote-1-py3-none-any.whl',size=3,archive_info=dict(hashes=dict(sha256=hashlib.sha256(b'xyz').hexdigest()))))
  local=dict(name='local',version='1',filename='local-1-py3-none-any.whl',bytes=3,sha256=hashlib.sha256(b'abc').hexdigest())
  return dict(install=[remote],local_wheels=[local])
 def test_local_and_remote_in_single_manifest(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp);r=self.report();(p/r['local_wheels'][0]['filename']).write_bytes(b'abc')
   with patch.object(c,'download',return_value=dict(bytes=3)):
    result=c.materialize(r,p)
   self.assertEqual(result['bytes'],6);self.assertEqual(len(result['wheels']),2)
 def test_tamper_blocks_network(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp);r=self.report();(p/r['local_wheels'][0]['filename']).write_bytes(b'bad')
   with patch.object(c,'download') as download:
    with self.assertRaises(ValueError):c.materialize(r,p)
    download.assert_not_called()
 def test_duplicate_and_escape_rejected(self):
  with tempfile.TemporaryDirectory() as tmp:
   for name,file in [('remote','remote-1-py3-none-any.whl'),('local','../local-1-py3-none-any.whl')]:
    r=self.report();r['local_wheels'][0].update(name=name,filename=file)
    with self.assertRaises(ValueError):c.reviewed_local_rows(r,tmp)
if __name__=='__main__':unittest.main()
