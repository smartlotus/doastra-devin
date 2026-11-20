import json
from pathlib import Path
import tempfile
import unittest
from .audit_saved import audit,ROOT

class CapsuleAuditTests(unittest.TestCase):
    def test_changed_budget_cannot_reset_saved_work(self):
        original=ROOT/'.runtime/smolvla_recovery_20261025/restored/runs/cloud'
        capsule=original/'checkpoints/recovery_00001_step_0000.pt'
        metadata=ROOT/'reports/smolvla_partial_resume_20261023/metadata_read_001'
        with tempfile.TemporaryDirectory(dir=ROOT/'.runtime') as folder:
            root=Path(folder);budget=json.loads((original/'BUDGET.json').read_bytes())
            budget['used']['episodes_committed']=0
            (root/'BUDGET.json').write_text(json.dumps(budget))
            with self.assertRaisesRegex(ValueError,'counters differ'):audit(root,capsule,metadata)
            budget=json.loads((original/'BUDGET.json').read_bytes());budget['spent_s']['evaluation']=0
            (root/'BUDGET.json').write_text(json.dumps(budget))
            with self.assertRaisesRegex(ValueError,'Lost elapsed budget'):audit(root,capsule,metadata)

if __name__=='__main__':unittest.main()
