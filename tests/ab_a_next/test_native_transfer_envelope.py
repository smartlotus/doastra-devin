"""Large manifests stay outside the bounded credential and receipt envelopes."""
import base64
import hashlib
import json
from pathlib import Path
import sys
import unittest
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'research/ab_a_next'))
import native_transfer_envelope as envelope


class EnvelopeTests(unittest.TestCase):
    def test_large_binding_is_digest_bound_and_cannot_add_credential_fields(self):
        static = {key: 'fixture' for key in envelope.STATIC}
        static['archive'] = dict(files=['source_' + str(i) for i in range(10000)])
        body = json.dumps(static).encode()
        credentials = dict(source_url='fixture-source', upload_url='fixture-upload',
                           drive_access_token='fixture-token', drive_expiry_epoch=1,
                           binding_sha256=hashlib.sha256(body).hexdigest())
        raw = json.dumps(credentials)
        self.assertLess(len(raw), 1024)
        self.assertGreater(len(body), 48 * 1024)
        self.assertEqual(envelope.compose(raw, body)['archive'], static['archive'])
        with self.assertRaises(ValueError):
            envelope.compose(raw, body + b' ')
        credentials['unexpected'] = True
        with self.assertRaises(ValueError):
            envelope.compose(json.dumps(credentials), body)

    def test_receipt_decoder_rejects_duplicate_and_trailing_compressed_payload(self):
        receipt = dict(status='FULL_BYTE_SHA256_PASS', automatic_replay=False)
        packed = zlib.compress(json.dumps(receipt).encode())
        line = envelope.PREFIX + base64.b64encode(packed).decode()
        self.assertEqual(envelope.decode_receipt_log('timestamp ' + line), receipt)
        with self.assertRaises(ValueError):
            envelope.decode_receipt_log(line + '\n' + line)
        with self.assertRaises(ValueError):
            envelope.decode_receipt_log(envelope.PREFIX + base64.b64encode(packed + b'other').decode())


if __name__ == '__main__':
    unittest.main()
