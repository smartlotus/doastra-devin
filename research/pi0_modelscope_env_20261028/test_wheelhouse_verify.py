import json, tempfile, unittest
from pathlib import Path
from research.pi0_modelscope_env_20261028.wheelhouse_verify import verify
class VerifyTests(unittest.TestCase):
 def test_exact_identity(self):
  with tempfile.TemporaryDirectory() as t:
   p=Path(t)/'a.whl'; p.write_bytes(b'abc'); m=Path(t)/'m.json'; m.write_text(json.dumps({'wheels':[{'filename':'a.whl','bytes':3,'sha256':'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad'}]}))
   self.assertEqual(verify(Path(t),m)['status'],'WHEELHOUSE_IDENTITY_VERIFIED')
 def test_rejects_tamper_and_escape(self):
  with tempfile.TemporaryDirectory() as t:
   m=Path(t)/'m.json'; m.write_text(json.dumps({'wheels':[{'filename':'../a.whl','bytes':3,'sha256':'0'*64}]}))
   with self.assertRaises(ValueError): verify(Path(t),m)
if __name__=='__main__':unittest.main()
