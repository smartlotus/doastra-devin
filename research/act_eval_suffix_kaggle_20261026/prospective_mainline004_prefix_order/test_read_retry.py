import unittest
from .read_retry import contents_class, IO_UNKNOWN


class TransportError(RuntimeError): pass


class ReadRetryTests(unittest.TestCase):
    def factory(self, failures, remaining=300):
        class Original:
            calls=0
            def download(self,path,target):
                self.calls+=1
                if failures:raise failures.pop(0)
                return 'verified'
            def upload(self,path,target):raise TransportError(IO_UNKNOWN)
        waits=[]; now=[0.0]
        def wait(delay):
            waits.append(delay); now[0]+=delay
        cls=contents_class(Original,TransportError,float(remaining),
                           clock=lambda:now[0],wait=wait)
        return cls(),waits

    def test_one_io_read_failure_recovers(self):
        obj,waits=self.factory([TransportError(IO_UNKNOWN)])
        self.assertEqual(obj.download('p','t'),'verified')
        self.assertEqual((obj.calls,waits),(2,[1]))

    def test_long_route_outage_recovers_inside_deadline(self):
        obj,waits=self.factory([TransportError(IO_UNKNOWN) for _ in range(10)],600)
        self.assertEqual(obj.download('p','t'),'verified')
        self.assertEqual(obj.calls,11)
        self.assertEqual(waits,[1,2,4,8,16,30,30,30,30,30])
        self.assertTrue(all(delay<=30 for delay in waits))

    def test_http_integrity_propagate_immediately(self):
        for error in (TransportError('PROVIDER_HTTP_403'), ValueError('bad hash')):
            obj,waits=self.factory([error])
            with self.assertRaises(type(error)):obj.download('p','t')
            self.assertEqual((obj.calls,waits),(1,[]))

    def test_deadline_refuses_even_the_first_retry(self):
        obj,waits=self.factory([TransportError(IO_UNKNOWN)],40)
        with self.assertRaises(TransportError):obj.download('p','t')
        self.assertEqual((obj.calls,waits),(1,[]))

    def test_outage_stops_before_run_deadline(self):
        obj,waits=self.factory([TransportError(IO_UNKNOWN) for _ in range(20)],60)
        with self.assertRaises(TransportError):obj.download('p','t')
        self.assertEqual(obj.calls,5)
        self.assertEqual(waits,[1,2,4,8])
        self.assertLess(sum(waits),60)

    def test_upload_unmodified(self):
        obj,waits=self.factory([])
        with self.assertRaises(TransportError):obj.upload('p','t')
        self.assertEqual((obj.calls,waits),(0,[]))
        self.assertIn('download',vars(type(obj)))
        self.assertNotIn('upload',vars(type(obj)))
