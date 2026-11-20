import unittest
from types import SimpleNamespace
from research import test_b1_range_restore_20261024 as fixture
from .range_inputs import get,InputBoundary

class MXRangeTests(unittest.TestCase):
    def test_real_http_uses_original_mx_closed_boundary(self):
        f=fixture.RangeTests();f.setUp();self.addCleanup(f.doCleanups)
        events=[]
        access=SimpleNamespace(boundary=lambda kind,unit:events.append((kind,unit)))
        # The HTTP fixture checks the adapter's in-flight state, not its old B1 stub.
        import requests
        f.objects.api.request=lambda method,url,expected,**kw:requests.request(method,url,timeout=(2,2),**kw)
        result=get(f.reference,f.root/'mx',f.objects.api,f.objects.module,access,f.root,f.bounded)
        self.assertEqual((f.root/'mx').read_bytes(),f.data)
        self.assertEqual(result['provider_writes'],0)
        self.assertEqual(events,[('save','INPUT_RANGE_1'),('save','INPUT_RANGE_2')])
        self.assertEqual(f.limits,[120])
    def test_no_exchange_no_get(self):
        with self.assertRaisesRegex(ValueError,'exchange required'):
            get({},None,None,None,None,None,None)
    def test_inflight_renewal_refused(self):
        b=InputBoundary(None,'.');b.inflight=True
        with self.assertRaisesRegex(ValueError,'open input GET'):b.ensure()

if __name__=='__main__':unittest.main()
