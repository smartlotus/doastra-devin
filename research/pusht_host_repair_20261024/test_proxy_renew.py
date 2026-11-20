import time
import unittest
from types import SimpleNamespace
from .proxy_renew import RefreshingContents


class ProxyTests(unittest.TestCase):
    def test_expired_proxy_refreshes_once_before_get_and_put(self):
        calls=[];events=[]
        new=SimpleNamespace(download=lambda *a:calls.append('GET'),upload=lambda *a:calls.append('PUT'))
        def refresh():calls.append('REFRESH');return dict(client=new,expiry=time.time()+3600,endpoint='original')
        old=SimpleNamespace(download=lambda *a:self.fail('expired client used'))
        c=RefreshingContents(old,0,'original',refresh,events.append)
        c.download('a','b');c.upload('c','d')
        self.assertEqual(calls,['REFRESH','GET','PUT']);self.assertEqual(len(events),1)
    def test_wrong_endpoint_never_replaces_client(self):
        old=object();c=RefreshingContents(old,0,'original',lambda:dict(client=object(),expiry=time.time()+3600,endpoint='other'),lambda x:None)
        with self.assertRaises(ValueError):c.ensure()
        self.assertIs(c.client,old)
    def test_io_error_never_replays_put(self):
        calls=[]
        def put(*args):calls.append('PUT');raise TimeoutError()
        c=RefreshingContents(SimpleNamespace(upload=put),time.time()+3600,'original',lambda:self.fail('unexpected refresh'),lambda x:None)
        with self.assertRaises(TimeoutError):c.upload('a','b')
        self.assertEqual(calls,['PUT'])


if __name__=='__main__':unittest.main()
