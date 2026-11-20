"""Offline validation of sealed bytes, extraction safety and CPU request only."""
import ast,hashlib,json,tarfile,unittest
from pathlib import Path
from .build import ROOT,OUT,validate_access
from .entry import safe
class Checks(unittest.TestCase):
 def test_archive(self):
  b=json.loads((OUT/'build003/BINDING.json').read_bytes());p=OUT/'build003/source051.bin'
  self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),b['archive_sha256'])
  with tarfile.open(p) as t:
   members={x.name:t.extractfile(x).read() for x in t};self.assertEqual(set(members),set(b['members']))
  for k,v in members.items():self.assertEqual(hashlib.sha256(v).hexdigest(),b['members'][k])
  plan=json.loads(members['reports/project_status_20261028/act_contact050/PLAN002.json'])
  for x in plan['files']:
   if x['path'].startswith('.runtime/'):continue # supplied by exact mounted native manifest
   self.assertEqual(hashlib.sha256(members[x['path']]).hexdigest(),x['sha256'])
  self.assertFalse(any(k.endswith(('.png','.npz','.stl','.whl','.deb')) for k in members))
 def test_notebook_and_cpu(self):
  b=OUT/'build003';n=json.loads((b/'notebook.ipynb').read_bytes());code=''.join(n['cells'][0]['source']);compile(code,'notebook','exec')
  self.assertIn(hashlib.sha256((b/'BINDING.json').read_bytes()).hexdigest(),code)
  r=json.loads((b/'REQUEST_FIELDS.json').read_bytes());self.assertIs(r['enable_gpu'],False);self.assertIs(r['enable_tpu'],False);self.assertNotIn('machine_shape',r);self.assertEqual(r['session_timeout_seconds'],1200)
 def test_path_traversal(self):
  for s in ('../bad','/absolute','x\\y'):
   with self.assertRaises(ValueError):safe(s)
 def test_access_rejects_token(self):
  with self.assertRaises(ValueError):validate_access({'access_token':'not-a-real-token'})
 def test_sources_parse(self):
  for p in Path(__file__).parent.glob('*.py'):ast.parse(p.read_text(encoding='utf-8-sig'))
if __name__=='__main__':unittest.main()
