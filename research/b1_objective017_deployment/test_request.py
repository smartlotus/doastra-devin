import json
from pathlib import Path
import tempfile
import unittest

from . import request
from .notebook import build


class RequestTests(unittest.TestCase):
    def test_pinned_request_and_reject_publication_intent_or_changed_source(self):
        with tempfile.TemporaryDirectory(dir=request.BASE) as temp:
            root = Path(temp)
            notebook = root/'notebook.ipynb'
            build(request.BASE/'packet001', notebook)
            readback = root/'readback.json'
            readback.write_text('{"status":"PUBLICATION_RETURNED_READBACK_REQUIRED"}')
            with self.assertRaises(ValueError):
                request.prepare(notebook, readback)
            receipt = {'status': 'PRIVATE_VERSION1_FULL_BYTES_VERIFIED', 'ref': request.REF+'/1',
                       'files': request.verify_files(request.BASE/'packet001'), 'gpu_calls': 0}
            readback.write_text(json.dumps(receipt))
            fields = request.prepare(notebook, readback)
            self.assertEqual(fields['session_timeout_seconds'], 2400)
            self.assertEqual(fields['machine_shape'], 'NvidiaTeslaT4')
            self.assertTrue(fields['is_private'])
            self.assertFalse(fields['enable_internet'])
            self.assertTrue(all(ref.endswith('/1') for ref in fields['dataset_data_sources']))
            changed = json.loads(notebook.read_bytes())
            changed['cells'][0]['source'].append('\nraise RuntimeError("drift")\n')
            notebook.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, 'reviewed current implementation'):
                request.prepare(notebook, readback)


if __name__ == '__main__':
    unittest.main()
