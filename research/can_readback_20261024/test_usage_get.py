import unittest
from types import SimpleNamespace
from unittest.mock import patch
from datetime import datetime,timezone,timedelta
import json
from requests.exceptions import SSLError,ReadTimeout,HTTPError
from .usage_get import fetch
from .usage_get import install
from scripts.colab_maintenance_20261021.runtime.windows_account_v1 import AccountTransport


class UsageGetTests(unittest.TestCase):
    def test_install_uses_fixed_token_readonly_session_and_instance_only(self):
        session=SimpleNamespace(headers={},close=lambda:None)
        target=SimpleNamespace(get_consumption_user_info=lambda:'old')
        other=SimpleNamespace(get_consumption_user_info=lambda:'unchanged')
        info={'token':'local-test-token','expiry':(datetime.now(timezone.utc)+timedelta(hours=1)).isoformat()}
        events=[]
        with patch('pathlib.Path.read_bytes',return_value=json.dumps(info).encode()), patch('research.pusht_dataset192_export_fix_20261023.transport_put_v4.plain_session',return_value=session), patch('scripts.colab_maintenance_20261021.runtime.windows_account_v1.make_client') as make:
            make.return_value=SimpleNamespace(session=session,get_consumption_user_info=lambda:23)
            install(target,'unused-local-fixture.json',events.append)
            self.assertEqual(target.get_consumption_user_info(),23)
            make.assert_called_once_with(http_session=session,allow_post=False)
        self.assertEqual(session.headers['Authorization'],'Bearer local-test-token')
        self.assertEqual(other.get_consumption_user_info(),'unchanged')
        self.assertNotIn('local-test-token',json.dumps(events))

    def run_case(self,values):
        sessions=[];events=[]
        def factory():
            value=values[len(sessions)];session=SimpleNamespace(closed=False)
            session.close=lambda:setattr(session,'closed',True);sessions.append(session)
            def get():
                if isinstance(value,Exception):raise value
                return value
            return SimpleNamespace(session=session,get_consumption_user_info=get)
        return lambda:fetch(factory,lambda:None,events.append),sessions,events

    def test_bad_record_then_success_closes_two_distinct_sessions(self):
        call,sessions,events=self.run_case([SSLError('DECRYPTION_FAILED_OR_BAD_RECORD_MAC'),17])
        self.assertEqual(call(),17);self.assertEqual(len(sessions),2)
        self.assertTrue(all(s.closed for s in sessions));self.assertIsNot(sessions[0],sessions[1])

    def test_two_timeouts_stop_exactly(self):
        call,sessions,_=self.run_case([ReadTimeout(),ReadTimeout()])
        with self.assertRaises(ReadTimeout):call()
        self.assertEqual(len(sessions),2);self.assertTrue(all(s.closed for s in sessions))

    def test_auth_and_certificate_errors_never_retry(self):
        for error in (HTTPError('401'),HTTPError('403'),SSLError('CERTIFICATE_VERIFY_FAILED')):
            call,sessions,_=self.run_case([error])
            with self.assertRaises(type(error)):call()
            self.assertEqual(len(sessions),1);self.assertTrue(sessions[0].closed)

    def test_expired_access_prevents_client_creation(self):
        def check():raise ValueError('expired')
        with self.assertRaises(ValueError):fetch(lambda:self.fail('client created'),check,lambda e:None)

    def test_readonly_transport_rejects_control_post(self):
        session=SimpleNamespace(request=lambda *a,**k:self.fail('POST reached HTTP'))
        with self.assertRaises(ValueError):AccountTransport(session,allow_post=False).request('POST','https://colab.research.google.com/tun/m/assign')


if __name__=='__main__':unittest.main()
