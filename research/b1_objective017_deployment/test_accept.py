import json
from pathlib import Path
import tempfile
import unittest

from .accept import accept
from .packet import ROOT


class AcceptanceTests(unittest.TestCase):
    def test_provider_version_and_executable_drift_rejected_before_reading_data(self):
        base = ROOT/'.runtime/b1_objective017_deployment'
        with tempfile.TemporaryDirectory(dir=base) as temp:
            root = Path(temp)
            notebook = {'cells': [{'cell_type': 'code', 'source': 'x=1'}]}
            (root/'notebook.json').write_text(json.dumps(notebook))
            source = {'metadata': {'id': 1, 'currentVersionNumber': 1},
                      'blob': {'source': json.dumps(notebook)}}
            terminal = {'kernel_id': 1, 'version': 2, 'ref': 'lotus30/pair', 'provider': {'status': 'COMPLETE'}}
            submission = {'kernelId': 1, 'versionNumber': 1, 'ref': '/code/lotus30/pair'}
            def check():
                (root/'source.json').write_text(json.dumps(source))
                (root/'terminal.json').write_text(json.dumps(terminal))
                (root/'submission.json').write_text(json.dumps(submission))
                return accept(root/'missing_output', root/'missing_schedule', root/'missing_data',
                    ROOT/'reports/project_status_20261028/b1_objective017/CONTRACT_CANDIDATE.json',
                    root/'notebook.json', root/'source.json', root/'terminal.json', root/'submission.json')
            with self.assertRaisesRegex(ValueError, 'identity mismatch'):
                check()
            terminal['version'] = 1
            source['blob']['source'] = json.dumps({'cells': [{'cell_type': 'code', 'source': 'x=2'}]})
            with self.assertRaisesRegex(ValueError, 'code differs'):
                check()
            submission['kernelId'] = 2
            with self.assertRaisesRegex(ValueError, 'original submission'):
                check()
            submission['kernelId'] = 1
            terminal['ref'] = 'lotus30/other-pair'
            with self.assertRaisesRegex(ValueError, 'reference differs'):
                check()


if __name__ == '__main__':
    unittest.main()
