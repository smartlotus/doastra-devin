import unittest
from research.b1_remaining_kaggle_20261025.paired_evaluation001.prepare import matrix

class MatrixTests(unittest.TestCase):
    def registration(self):
        return dict(optimizer_seeds=[886101,886102,886103],development_roots=list(range(941000,941020)),confirmation_roots=list(range(942000,942040)))
    def test_complete_pairing_and_no_outcomes_or_replay_admission(self):
        rows=matrix(self.registration())
        self.assertEqual(len(rows),360)
        self.assertEqual(len({(r['phase'],r['model_id'],r['root']) for r in rows}),360)
        self.assertTrue(all(r['outcome'] is None and r['execution_state']=='UNADMITTED' for r in rows))
        old=[r for r in rows if r['prior_exposure'].startswith('KNOWN_')]
        self.assertEqual(len(old),1)
        self.assertEqual(old[0]['root'],941001)
    def test_no_seed_drop_or_short_confirmation(self):
        for key,value in [('optimizer_seeds',[886101,886102]),('confirmation_roots',list(range(942000,942039)))]:
            reg=self.registration();reg[key]=value
            with self.assertRaises(ValueError):matrix(reg)

if __name__=='__main__':unittest.main()
