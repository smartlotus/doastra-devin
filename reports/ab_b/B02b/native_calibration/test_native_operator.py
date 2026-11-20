"""Manual scoped STOP lifecycle, isolated from every real run."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import native_formal_entry as entry
import native_operator as operator


class OperatorFixtures(unittest.TestCase):
    def test_pause_handled_without_clearing_an_uncertain_save(self):
        entry.configure()
        spec,_ = entry.load()
        with tempfile.TemporaryDirectory(prefix="native-control-CPU-FIXTURE-",dir=entry.ROOT/".runtime/ab_b_local_20261110") as temporary:
            runtime = Path(temporary)
            with patch.object(entry,"RUNTIME",runtime),patch.object(entry,"load",return_value=(spec,{})):
                self.assertEqual(operator.operate("Pause"),0)
                self.assertTrue((runtime/"STOP").exists())
                self.assertEqual(operator.operate("Resume"),0)
                self.assertFalse((runtime/"STOP").exists())
                self.assertEqual(len(list(runtime.glob("STOP_HANDLED_*.txt"))),1)
                operator.operate("Pause")
                (runtime/"shard_01").mkdir()
                (runtime/"shard_01/SAVE_ATTEMPT.json").write_text("{}")
                with self.assertRaisesRegex(RuntimeError,"Submitted/uncertain"):
                    operator.operate("Resume")
                self.assertTrue((runtime/"STOP").exists())


if __name__ == "__main__":
    unittest.main()
