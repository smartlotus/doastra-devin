import copy
import hashlib
from pathlib import Path
import tempfile
import unittest

from .audit_inputs import verify_ordered_archive


class RangeTests(unittest.TestCase):
    def test_original_ranges_and_whole_hash(self):
        raw=b'original-data';cut=4
        desc={'artifact':{'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()},'parts':[
            {'index':1,'offset':0,'bytes':cut,'sha256':hashlib.sha256(raw[:cut]).hexdigest()},
            {'index':2,'offset':cut,'bytes':len(raw)-cut,'sha256':hashlib.sha256(raw[cut:]).hexdigest()}]}
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'data.tar';path.write_bytes(raw)
            self.assertEqual(verify_ordered_archive(path,desc)['parts'],2)
            for field,value in [('offset',5),('index',3),('sha256','0'*64)]:
                bad=copy.deepcopy(desc);bad['parts'][1][field]=value
                with self.subTest(field=field),self.assertRaises(ValueError):verify_ordered_archive(path,bad)
            path.write_bytes(raw+b'other')
            with self.assertRaisesRegex(ValueError,'tail'):verify_ordered_archive(path,desc)
            path.write_bytes(raw[:-1])
            with self.assertRaisesRegex(ValueError,'Truncated'):verify_ordered_archive(path,desc)


if __name__=='__main__':unittest.main()
