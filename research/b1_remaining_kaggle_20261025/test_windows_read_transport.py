import unittest
from unittest.mock import patch
from types import SimpleNamespace
from requests import Request
from .windows_read_transport import send


class NativeReadTests(unittest.TestCase):
    def test_sdk_response_and_credentials_stay_off_argv(self):
        req=Request('POST','https://api.kaggle.com/v1/kernels.KernelsApiService/GetKernel',
                    headers={'Authorization':'fixture-secret'},json={'userName':'lotus30'}).prepare()
        with patch('subprocess.run',return_value=SimpleNamespace(returncode=0,stdout=b'{"ok":true}\n200')) as run:
            self.assertEqual(send(req).json(),{'ok':True})
        argv=run.call_args.args[0];self.assertNotIn('fixture-secret',' '.join(argv))
        self.assertNotIn('--insecure',argv);self.assertNotIn('--location',argv)
        self.assertIn(b'fixture-secret',run.call_args.kwargs['input'])

    def test_mutation_and_other_hosts_cannot_reach_transport(self):
        for url in ('https://api.kaggle.com/v1/kernels.KernelsApiService/SaveKernel',
                    'https://other.test/v1/kernels.KernelsApiService/GetKernel'):
            with patch('subprocess.run') as run:
                with self.assertRaises(ValueError):send(Request('POST',url).prepare())
                run.assert_not_called()

if __name__=='__main__':unittest.main()
