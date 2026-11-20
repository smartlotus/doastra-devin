"""Run in the existing SDK interpreter; no live provider calls."""
import tempfile
from pathlib import Path
from types import SimpleNamespace as N
import unittest
from unittest.mock import patch

from research.pusht_formal_act_20261024.portable_unit.manifest import read
from . import reference_dispatch as module


class Client:
    def __init__(self,raw=None,status=200,error=None):
        self.calls=[];self.raw=raw;self.status=status;self.error=error
        self.session=N(adapters={'https':N(max_retries=N(total=0))},send=self.send)
        self.http=N(_session=self.session,_verbose=False,
            _get_request_url=lambda service,method:'https://fixture.invalid/SaveKernel')
        self.kernels=N(kernels_api_client=N(save_kernel=self.save))
    def send(self,request,**settings):
        self.calls.append(settings)
        if self.error:raise self.error
        return N(status_code=self.status)
    def save(self,request):
        self.session.send(N(method='POST',url='https://fixture.invalid/SaveKernel'))
        return N(to_dict=lambda:self.raw)
    def http_client(self):return self.http
    def __enter__(self):return self
    def __exit__(self,*args):pass


class DispatchTests(unittest.TestCase):
    def setUp(self):
        temporary=tempfile.TemporaryDirectory(dir=module.ROOT/'.runtime');self.addCleanup(temporary.cleanup)
        self.operation=Path(temporary.name)/'submission'
        for name,value in [('OPERATION',self.operation),('preflight',lambda api:{'scope':module.SCOPE}),
                           ('request',lambda:object())]:
            patched=patch.object(module,name,value);patched.start();self.addCleanup(patched.stop)
        self.raw=dict(kernelId=123,versionNumber=1,ref='/code/'+module.SLUG)
    def run_dispatch(self,client,route=lambda *args:{'fixture_only':True}):
        api=N(build_kaggle_client=lambda:client)
        return module.dispatch(api,route)

    def test_default_denies_without_live_stop_integration(self):
        client=Client(self.raw)
        with self.assertRaisesRegex(ValueError,'dispatch disabled'):self.run_dispatch(client,None)
        self.assertEqual(client.calls,[]);self.assertFalse(self.operation.exists())

    def test_one_send_raw_response_first_and_canonical_repeat_denied(self):
        client=Client(self.raw);result=self.run_dispatch(client)
        self.assertEqual(result['status'],'SUBMITTED_SOURCE_UNVERIFIED')
        self.assertEqual(read(self.operation/'SAVE_RESPONSE.json'),self.raw)
        self.assertEqual(client.calls,[dict(allow_redirects=False,timeout=(15,90))])
        with self.assertRaises(FileExistsError):self.run_dispatch(client)
        self.assertEqual(len(client.calls),1)

    def test_timeout_and_redirect_never_resend(self):
        client=Client(self.raw,error=TimeoutError('fixture'))
        with self.assertRaises(TimeoutError):self.run_dispatch(client)
        self.assertEqual(read(self.operation/'ERROR.json')['status'],'UNKNOWN_RECONCILE_NO_RETRY')
        with self.assertRaises(FileExistsError):self.run_dispatch(client)
        self.assertEqual(len(client.calls),1)
        separate=Client(self.raw,status=307)
        with module.single_save_transport(separate):
            with self.assertRaisesRegex(RuntimeError,'Redirect'):separate.save(object())
            with self.assertRaisesRegex(ValueError,'Exactly one'):separate.save(object())
        self.assertEqual(len(separate.calls),1)

    def test_malformed_success_preserves_raw_and_never_retries(self):
        raw={'error':'fixture'};client=Client(raw)
        with self.assertRaises(ValueError):self.run_dispatch(client)
        self.assertEqual(read(self.operation/'SAVE_RESPONSE.json'),raw)
        with self.assertRaises(FileExistsError):self.run_dispatch(client)
        self.assertEqual(len(client.calls),1)

    def test_stop_failure_prevents_durable_attempt_and_send(self):
        def stopped(*args):raise RuntimeError('control unavailable')
        client=Client(self.raw)
        with self.assertRaisesRegex(RuntimeError,'control unavailable'):self.run_dispatch(client,stopped)
        self.assertFalse(self.operation.exists());self.assertEqual(client.calls,[])

    def test_transport_restored_after_exception_and_retries_rejected(self):
        client=Client(self.raw);original=client.session.send
        with self.assertRaises(RuntimeError):
            with module.single_save_transport(client):raise RuntimeError('fixture')
        self.assertIs(client.session.send,original)
        client.session.adapters['https'].max_retries.total=3
        with self.assertRaisesRegex(ValueError,'retries'):
            with module.single_save_transport(client):pass

    def test_crash_before_response_keeps_attempt_even_without_error_receipt(self):
        client=Client(self.raw);real=module.atomic
        def interrupted(path,value):
            if Path(path).name in ('SAVE_RESPONSE.json','ERROR.json'):raise OSError('fixture disk failure')
            return real(path,value)
        with patch.object(module,'atomic',side_effect=interrupted):
            with self.assertRaises(OSError):self.run_dispatch(client)
        self.assertTrue((self.operation/'SAVE_ATTEMPT.json').exists())
        with self.assertRaises(FileExistsError):self.run_dispatch(client)
        self.assertEqual(len(client.calls),1)


class ActualFrozenRequestTests(unittest.TestCase):
    def test_own_inventory_requires_all_pages_and_rejects_existing_target(self):
        pages=iter([N(kernels=[N(ref='lotus30/previous-one')],next_page_token='next'),
                    N(kernels=[N(ref=module.SLUG)],next_page_token='')])
        calls=[]
        def listing(**kwargs):calls.append(kwargs);return next(pages)
        with self.assertRaisesRegex(ValueError,'already exists'):module.target_absent(N(kernels_list_with_response=listing))
        self.assertEqual([c['page_token'] for c in calls],[None,'next'])
        self.assertTrue(all(c['mine'] and c['user']=='lotus30' for c in calls))

    def test_absent_inventory_and_invalid_repeated_cursor(self):
        api=N(kernels_list_with_response=lambda **kwargs:N(kernels=[N(ref='lotus30/previous-one')],next_page_token=''))
        self.assertEqual(module.target_absent(api)['own_notebook_count'],1)
        api=N(kernels_list_with_response=lambda **kwargs:N(kernels=[],next_page_token='again'))
        with self.assertRaisesRegex(ValueError,'Repeated'):module.target_absent(api)

    def test_real_frozen_request_and_provider_readback(self):
        # Local145MB state SHA read only; no deserialization/model/provider call.
        request=module.request()
        self.assertEqual(module.hashlib.sha256(request.text.encode('utf-8')).hexdigest(),module.NOTEBOOK_SHA)
        self.assertEqual(request.session_timeout_seconds,2400)
        self.assertEqual(request.dataset_data_sources[-1],
            'lotus30/b1-mounted-reference-qual001-ca358cda73/1')
        self.assertTrue(request.is_private);self.assertTrue(request.enable_gpu)
        self.assertFalse(request.enable_internet);self.assertEqual(request.kernel_data_sources,[])


if __name__=='__main__':unittest.main()
