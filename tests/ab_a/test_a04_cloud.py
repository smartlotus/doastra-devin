"""Cloud closeout preserves the actual paired-label prefix after interruption."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'research/ab_a'))
import a04_cloud as cloud


class A04CloudCloseoutTests(unittest.TestCase):
    def test_hard_exit_marks_started_branch_unknown_and_keeps_later_slot(self):
        slots = [dict(cut_id='a'), dict(cut_id='b')]
        spec = dict(run_id='bound', binding='fixed', mode='PAIR_COLLECTION_AND_FIT', slots=slots)
        known = dict(status='SUCCESS', committed=True, full_success=True, evidence_sha256='a'*64)
        not_run = dict(status='NOT_RUN', committed=False, full_success=None, evidence_sha256=None)
        prefix = dict(run_id='bound', binding='fixed', status='A04_PAIR_COLLECTION_IN_PROGRESS',
            rows=[dict(slot=slots[0], label=None, branches={'continue': known, 'replace': not_run},
                       missing_reasons=['replace:MISSING_BRANCH'])])
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'PAIR_LABELS.json').write_text(json.dumps(prefix))
            (root/'BRANCH_a_replace.jsonl.gz').write_bytes(b'incomplete stream')
            (root/'BUDGET.json').write_text(json.dumps(dict(pending='a_replace:native:2')))
            result = cloud.reconcile(spec, root, dict(error_type='TimeoutExpired'))
            first, later = result['pair_labels']['rows']
            self.assertEqual(first['branches']['continue'], known)
            self.assertEqual(first['branches']['replace']['status'], 'TECHNICAL_UNKNOWN')
            self.assertEqual(later['branches']['continue']['status'], 'NOT_RUN')
            self.assertEqual(result['counts']['pending'], 'a_replace:native:2')
            self.assertEqual(result['status'], 'A04_INCOMPLETE')


if __name__ == '__main__':
    unittest.main()
