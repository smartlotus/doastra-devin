"""No OAuth, network, Colab, browser or runtime operations."""
from pathlib import Path
import io
import json
import tempfile
import unittest
from unittest.mock import patch

from scripts.colab_cli_20261020.drive_cli_failure import DriveFailureStream,matching_failure


class FailureTests(unittest.TestCase):
    def test_split_cli_error_saves_status_without_sensitive_payload(self):
        with tempfile.TemporaryDirectory() as d,patch('time.time',return_value=100):
            output=io.StringIO();path=Path(d)/'failure.json'
            stream=DriveFailureStream(output,path,{'endpoint':'owned','contract_id':'contract',
                                                  'oauth_state':'PRIVATE_STATE','access_token':'PRIVATE_TOKEN'})
            for part in ('[colab] Error propa','gating: 400 https://example.test/?state=PRIVATE_STATE token=PRIVATE_TOKEN'):
                stream.write(part)
            event=json.loads(path.read_text())
            self.assertEqual(event['http_status'],400)
            self.assertNotIn('PRIVATE',path.read_text())
            self.assertEqual(matching_failure(path,dict(endpoint='owned',contract_id='contract',allocated_wall=90)),event)

    def test_old_or_other_vm_receipt_never_stops_current_scope(self):
        with tempfile.TemporaryDirectory() as d,patch('time.time',return_value=100):
            p=Path(d)/'failure.json';DriveFailureStream(io.StringIO(),p,dict(endpoint='old',contract_id='c')).write('Error propagating: 400')
            for a in (dict(endpoint='new',contract_id='c',allocated_wall=90),
                      dict(endpoint='old',contract_id='other',allocated_wall=90),
                      dict(endpoint='old',contract_id='c',allocated_wall=101)):
                self.assertIsNone(matching_failure(p,a))

    def test_success_or_http400_inside_generic_html_does_not_create_failure(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'failure.json';stream=DriveFailureStream(io.StringIO(),p,{})
            stream.write('Credentials propagated. Resuming mount... HTTP400 <html>')
            self.assertFalse(p.exists())

    def test_first_receipt_is_preserved_and_stream_output_unchanged(self):
        with tempfile.TemporaryDirectory() as d,patch('time.time',return_value=100):
            p=Path(d)/'failure.json';out=io.StringIO();s=DriveFailureStream(out,p,{})
            s.write('Error propagating: 400');first=p.read_bytes();s.write('Error propagating: 403');s.flush()
            self.assertEqual(p.read_bytes(),first)
            self.assertEqual(out.getvalue(),'Error propagating: 400Error propagating: 403')


if __name__=='__main__':unittest.main()
