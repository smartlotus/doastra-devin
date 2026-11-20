import json
import types
import unittest
from unittest.mock import patch
from . import provider_cpu_output_recovery as r


class RecoveryTests(unittest.TestCase):
    def request(self, path=None, slug='act-exact-runtime-cpu001'):
        return types.SimpleNamespace(method='POST',
            url='https://api.kaggle.com' + (path or r.RPC),
            body=json.dumps(dict(userName='lotus30', kernelSlug=slug)), headers={})

    def test_mutation_and_other_kernel_refused_without_network(self):
        with patch.object(r.subprocess, 'run') as run:
            for req in (self.request('/v1/kernels.KernelsApiService/SaveKernel'),
                        self.request(slug='other')):
                with self.assertRaises(ValueError):
                    r.native_list(req)
            run.assert_not_called()

    def test_list_is_bounded_and_credentials_not_on_argv(self):
        req = self.request(); req.headers['Authorization'] = 'Bearer fixture'
        with patch.object(r.subprocess, 'run', return_value=types.SimpleNamespace(
                returncode=0, stdout=b'{"files":[]}\n200')) as run:
            self.assertEqual(r.native_list(req).json(), {'files': []})
            self.assertNotIn('fixture', str(run.call_args.args))
            self.assertIn(b'Bearer fixture', run.call_args.kwargs['input'])
            self.assertEqual(run.call_args.kwargs['timeout'], 35)

    def test_oversize_refused(self):
        with patch.object(r.subprocess, 'run', return_value=types.SimpleNamespace(
                returncode=0, stdout=b'x' * (r.LIMIT + 1))):
            with self.assertRaises(RuntimeError):
                r.native_list(self.request())

    def test_no_scientific_admission(self):
        v = dict(status='PASS', identity=dict(python=r.p.EXPECTED),
                 model_calls=0, native_simulation_calls=0, gpu_calls=0, qualification_calls=0)
        self.assertFalse(r.validate_receipt(v)['scientific_admission'])
        v['model_calls'] = 1
        with self.assertRaises(ValueError):
            r.validate_receipt(v)


if __name__ == '__main__':
    unittest.main()
