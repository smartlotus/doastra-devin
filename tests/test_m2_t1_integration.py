"""Actual public T1 hook with private filesystem, fake auth/transport only; WSL."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts.colab_cli_20261020 import m2_auth_tick as auth
from scripts.colab_cli_20261020.m2_common import message,write,read,sha


@unittest.skipUnless(sys.platform=='linux','Public fcntl/T1 integration runs through project WSL')
class Tests(unittest.TestCase):
    def run_case(self,wrong_readback=False,short_expiry=False):
        transport,_=auth.load_public_modules()
        with tempfile.TemporaryDirectory(prefix='m2_t1_fixture_',dir=auth.ROOT/'.runtime') as directory:
            local=Path(directory);vm=local/'fake_vm';vm.mkdir()
            write(local/'ALLOCATION.json',dict(contract_id='synthetic',endpoint='fixture-only',hard_deadline=9999999999))
            request=message(dict(contract_id='synthetic',endpoint='fixture-only',request_id='qualify_1',
                unit_seconds=2400,sync_seconds=180,pending=[],force_refresh=True))
            rq=local/'request.json';out=local/'response.json';write(rq,request)
            calls=[]
            class FakeAuth:
                def bearer(self,force=False):
                    calls.append(force)
                    return 'SYNTHETIC_NEVER_A_REAL_TOKEN',datetime.now(timezone.utc)+timedelta(seconds=1000 if short_expiry else 3600)
            real_read=auth.read
            def reader(path):
                if Path(path).name=='EXECUTION_CONTRACT.json':
                    return {'public_source_sha256':{name:sha(auth.PUBLIC/name) for name in ['drive_transport.py','controller_access.py']}}
                return real_read(path)
            transfers=[]
            def transfer(arguments,deadline):
                transfers.append(arguments[0])
                if arguments[0]=='upload':
                    source=auth.ROOT/arguments[-2];remote=vm/Path(arguments[-1]).name
                    remote.write_bytes(source.read_bytes() if not wrong_readback else b'{"partial":true}')
                else:
                    remote=vm/Path(arguments[-2]).name;target=auth.ROOT/arguments[-1]
                    target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(remote.read_bytes())
                return b''
            with patch.object(auth,'LOCAL',local),patch.object(auth,'read',side_effect=reader), \
                    patch.object(auth,'owned_cli',side_effect=transfer),patch.object(transport,'LocalAuth',return_value=FakeAuth()):
                auth.run(rq,out)
            return read(out),calls,transfers

    def test_force_refresh_actual_hook_and_private_readback_select_slot(self):
        result,calls,transfers=self.run_case()
        self.assertTrue(calls[0]);self.assertTrue(result['refresh_completed'])
        self.assertTrue(result['decision']['start_new_work'])
        self.assertTrue(result['decision']['published_readback'])
        self.assertEqual(transfers,['upload','download'])
        self.assertTrue(result['selected']['path'].startswith('/content/m2_access_'))
        self.assertNotIn('SYNTHETIC_NEVER_A_REAL_TOKEN',json.dumps(result))

    def test_partial_candidate_never_selected_or_admitted(self):
        result,_,_=self.run_case(wrong_readback=True)
        self.assertFalse(result['decision']['sync_allowed'])
        self.assertIsNone(result['selected'])

    def test_insufficient_actual_expiry_not_faked_or_published(self):
        result,calls,transfers=self.run_case(short_expiry=True)
        self.assertFalse(result['decision']['start_new_work'])
        self.assertEqual(transfers,[])
        self.assertIsNone(result['selected'])


if __name__=='__main__':unittest.main()
