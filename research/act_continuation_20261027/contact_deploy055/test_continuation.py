import hashlib
import json
import unittest
from .continuation import make_notebook,configured,REF,ACCESS

class ContinuationTest(unittest.TestCase):
    def test_original_binding_checked_before_public_access_replacement(self):
        original={'access':{'ref':'old/1','expires_at_epoch':1}}
        fresh={'ref':ACCESS+'/1','bytes':123,'sha256':'a'*64,'expires_at_epoch':9999999999}
        code=''.join(make_notebook(original,fresh)['cells'][0]['source'])
        self.assertIn(hashlib.sha256(json.dumps(original,indent=2).encode()).hexdigest(),code)
        self.assertLess(code.index('==BINDING_SHA'),code.index("binding['access']="))
        self.assertLess(code.index("binding['access']="),code.index("assert binding['access']['expires_at_epoch']"))
        self.assertIn('source.mkdir(parents=True,exist_ok=False)',code)
        self.assertEqual(original['access']['ref'],'old/1')
    def test_real_readonly_routing_preserves_source_and_science(self):
        m=configured()
        self.assertEqual(m.REF,REF)
        self.assertEqual(m.INPUT,'lotus30/act-contact-source052')
        self.assertEqual(m.ACCESS,ACCESS)
        self.assertEqual(m.build.ROOT,m.ROOT)

if __name__=='__main__':unittest.main()
