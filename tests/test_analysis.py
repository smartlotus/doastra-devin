import unittest
from spatial.analysis import summarize,paired_table
class AnalysisTests(unittest.TestCase):
    def test_repeated_seeds_not_independent(self):
        rows=[dict(variant="a",condition="home",seed=s,repeat=r,success=False,valid=True,wall_s=1,final_dxy=.1)
              for s in range(20) for r in range(3)]
        row=summarize(rows)[0]
        self.assertEqual(row["independent_initial_states"],20)
        self.assertGreater(row["upper"],0)
    def test_no_mcnemar_on_repeats(self):
        rows=[dict(variant=v,condition="home",seed=1,repeat=r,success=v=="a",valid=True)
              for r in range(3) for v in ("a","b")]
        self.assertIsNone(paired_table(rows)[0]["p_exact"])

