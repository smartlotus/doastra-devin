"""Only tests the Can adapter; public transport's own checks are not repeated."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch

from extensions.can_r2.public_drive_adapter import PublicDrive,storage_probe,PROVIDER_TIER

ROOT=Path(__file__).resolve().parents[2]


class PublicAdapterTests(unittest.TestCase):
    def setup_case(self,folder):
        b=Path(folder);(b/'source').mkdir();script=b/'source/shared_drive.py';script.write_text('# fixture, never executed\n')
        ns=b/'DRIVE_NAMESPACE_CAN.json';ns.write_text(json.dumps(dict(schema='doastra.drive.namespace.v1',line='can',parent_id='fixture-can-parent')))
        token=b/'private_access.json';token.write_text(json.dumps(dict(access_token='fixture-not-real',expires_at_epoch=time.time()+3600,scopes=['https://www.googleapis.com/auth/drive.readonly','https://www.googleapis.com/auth/drive.file'])))
        c=dict(storage=dict(kind='PUBLIC_DRIVE_API_V1',source_file='shared_drive.py',source_sha256=hashlib.sha256(script.read_bytes()).hexdigest(),namespace_sha256=hashlib.sha256(ns.read_bytes()).hexdigest()),output_bytes=1024**2,restore_deadline_epoch=time.time()+60)
        return b,token,c

    def runner(self,cmd,**kwargs):
        if 'import-namespace' in cmd:result=dict(status='EXISTING_NAMESPACE_BOUND_NO_FOLDER_CREATE',line='can',parent_id='fixture-can-parent')
        elif 'put' in cmd:
            p=Path(cmd[cmd.index('--source')+1]);result=dict(tier=PROVIDER_TIER,bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),line='can',parent_id='fixture-can-parent',file_id='fixture-object')
        else:raise AssertionError('No real provider command is permitted')
        return subprocess.CompletedProcess(cmd,0,json.dumps(result),'')

    def test_probe_requires_exact_namespace_and_provider_byte_receipt(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.runtime') as folder:
            b,token,c=self.setup_case(folder)
            with patch.dict(os.environ,{'CAN_ACCESS_TOKEN_FILE':str(token)}):proof=storage_probe(b,c,runner=self.runner)
            self.assertEqual(proof['status'],'CURRENT_VM_PROVIDER_STORAGE_PROBE_PASS')
            self.assertTrue(proof['receipt']['provider_readback']);self.assertLessEqual(proof['bytes'],4096)
            self.assertFalse((b/'MOUNT_PROBE.json').exists())

    def test_expired_or_master_credential_refuses_before_public_command(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.runtime') as folder:
            b,token,c=self.setup_case(folder);value=json.loads(token.read_text())
            def no_calls(*a,**k):raise AssertionError('No command before credential qualification')
            with patch.dict(os.environ,{'CAN_ACCESS_TOKEN_FILE':str(token)}):
                client=PublicDrive(b,c,runner=no_calls)
                token.write_text(json.dumps(dict(value,expires_at_epoch=time.time()+5)))
                with self.assertRaisesRegex(ValueError,'RENEWAL_REQUIRED'):client.bind(time.time()+30)
                token.write_text(json.dumps(dict(value,refresh_token='must-not-be-on-VM')))
                with self.assertRaisesRegex(ValueError,'master'):client.bind(time.time()+30)

    def test_mount_only_receipt_cannot_advance_provider_gate(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.runtime') as folder:
            b,token,c=self.setup_case(folder);p=b/'evidence.bin';p.write_bytes(b'fixture')
            def downgraded(cmd,**kwargs):
                result=json.loads(self.runner(cmd,**kwargs).stdout);result['tier']='DRIVE_MOUNT_READBACK'
                return subprocess.CompletedProcess(cmd,0,json.dumps(result),'')
            with patch.dict(os.environ,{'CAN_ACCESS_TOKEN_FILE':str(token)}):
                with self.assertRaisesRegex(ValueError,'provider full'):PublicDrive(b,c,runner=downgraded).put(p,'fixture-generation',time.time()+30)

    def test_failed_public_command_does_not_leak_untrusted_error_details(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.runtime') as folder:
            b,token,c=self.setup_case(folder)
            def failed(cmd,**kwargs):return subprocess.CompletedProcess(cmd,1,json.dumps(dict(reason='https://provider.invalid/?access_token=SECRET')),'SECRET')
            with patch.dict(os.environ,{'CAN_ACCESS_TOKEN_FILE':str(token)}):
                with self.assertRaisesRegex(RuntimeError,'DETAIL_REDACTED') as caught:PublicDrive(b,c,runner=failed).bind(time.time()+30)
                self.assertNotIn('SECRET',str(caught.exception))


if __name__=='__main__':unittest.main(verbosity=2)
