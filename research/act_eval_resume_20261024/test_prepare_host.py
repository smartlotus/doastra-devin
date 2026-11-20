import json
import tempfile
import unittest
from pathlib import Path
from .prepare_host import prepare, ROOT
from research.act_eval_suffix_20261024.host import validate


class PrepareHostTests(unittest.TestCase):
    def test_actual_packet_closure_and_no_allocation_side_effects(self):
        with tempfile.TemporaryDirectory(dir=ROOT / '.runtime') as temp:
            dest = Path(temp) / ('host_' + Path(temp).name)
            report = prepare(dest, ROOT / '.runtime/act_eval_resume_20261024/packet002',
                             ROOT / 'reports/act_eval_resume_20261024/RESTORE_PLAN_001.json')
            self.assertEqual(report['remaining_episodes'], 376)
            self.assertEqual(report['preserved_completed'], 7)
            self.assertFalse(report['admission_issued'])
            p = dest / 'HOST_BINDING_DRAFT.json'
            b = json.loads(p.read_text())
            self.assertFalse(Path(b['run_dir']).exists())
            self.assertFalse(Path(b['private_dir']).exists())
            del b['source_sha256']['research/pusht_host_repair_20261024/kernel_reconnect.py']
            p.write_text(json.dumps(b))
            with self.assertRaisesRegex(ValueError, 'host sources'):
                validate(p, require_access=False)
            with self.assertRaises(FileExistsError):
                prepare(dest, ROOT / '.runtime/act_eval_resume_20261024/packet002',
                        ROOT / 'reports/act_eval_resume_20261024/RESTORE_PLAN_001.json')
