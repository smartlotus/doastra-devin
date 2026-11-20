"""Only transient read failures may retry; mutation calls never use this helper."""
import unittest
from requests import Response
from requests.exceptions import SSLError, HTTPError
from .provider_snapshot import read_retry


class SnapshotRetryTests(unittest.TestCase):
    def test_transient_ssl_then_same_read_succeeds(self):
        calls=[];delays=[]
        def read():
            calls.append('same-read')
            if len(calls)<3:raise SSLError('fixture')
            return {'status':'COMPLETE'}
        self.assertEqual(read_retry(read,sleep=delays.append),{'status':'COMPLETE'})
        self.assertEqual(delays,[2,4]);self.assertEqual(len(calls),3)

    def test_ssl_retry_is_bounded(self):
        calls=[]
        def read():
            calls.append(1);raise SSLError('fixture')
        with self.assertRaises(SSLError):read_retry(read,sleep=lambda _:None)
        self.assertEqual(len(calls),3)

    def test_permission_and_identity_errors_are_not_retried(self):
        response=Response();response.status_code=403
        for error in (HTTPError(response=response),ValueError('identity differs')):
            calls=[]
            def read():calls.append(1);raise error
            with self.assertRaises(type(error)):read_retry(read,sleep=lambda _:None)
            self.assertEqual(len(calls),1)

if __name__=='__main__':unittest.main()
