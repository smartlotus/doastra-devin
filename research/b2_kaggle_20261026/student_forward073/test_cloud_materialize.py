import io, hashlib, tarfile, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import cloud_materialize as c
class Tests(unittest.TestCase):
 def test_bounded_copy(self):
  with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as d:
   d=Path(d); h=hashlib.sha256(b"abc").hexdigest()
   for name,size,sha,budget in [("cap",3,h,dict(written=0,cap=2,floor=0)),("identity",3,"0",dict(written=0,cap=3,floor=0)),("long",2,h,dict(written=0,cap=3,floor=0)),("disk",3,h,dict(written=0,cap=3,floor=10**30))]:
    with self.subTest(name=name),self.assertRaises(ValueError):c.bounded_copy(io.BytesIO(b"abc"),d/name,size,sha,budget)
   c.bounded_copy(io.BytesIO(b"abc"),d/"ok",3,h,dict(written=0,cap=3,floor=0));self.assertEqual((d/"ok").read_bytes(),b"abc")
 def test_member_identity_and_missing(self):
  with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as d:
   p=Path(d)/"x.tar"
   with tarfile.open(p,"w") as t:
    i=tarfile.TarInfo("a");i.size=3;t.addfile(i,io.BytesIO(b"abc"))
   h=hashlib.sha256(b"abc").hexdigest();self.assertEqual(c.catalog(p,{"a":h})["a"]["bytes"],3)
   for required in ({"missing":h},{"a":"wrong"}):
    with self.assertRaises(ValueError):c.catalog(p,required)
 def test_cloud_boundary(self):
  with patch.object(c.sys,"platform","win32"),self.assertRaises(ValueError):c.cloud_guard("/kaggle/working/new",{})
  with patch.object(c.sys,"platform","linux"),self.assertRaises(ValueError):c.cloud_guard("/outside",{})
 def test_real_plan(self):
  bundle=c.o.ROOT/"reports/b2_kaggle_20261026/student_forward073/revision002/final001"
  m,p=c.validate_plan(bundle);self.assertEqual(len(p["packet_members"])+len(p["trace_members"]),121);self.assertEqual(p["copy_bytes"]["symlink"],49787617)
if __name__=="__main__":unittest.main()
