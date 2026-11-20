import copy
import unittest
from unittest.mock import patch
from scripts.maintenance import b1_archive_cache_policy_mid as mid
from scripts.maintenance import test_b1_archive_cache_policy_extra as previous_tests


class MidTests(unittest.TestCase):
    def test_exact_paths_and_preserved_generations(self):
        for index in (6,7,8):
            names=mid.paths_for(index)
            self.assertEqual(len(names),4)
            self.assertTrue(names[0].endswith(f'unit{index:03d}/export/state.pt'))
            self.assertTrue(all(f'unit{index+1:03d}/predecessor_' in p for p in names[1:]))
            self.assertFalse(any('/unit010/' in p or '/unit009/export/' in p for p in names))
        for index in (0,1,2,5,9,10,True):
            with self.assertRaises(ValueError):mid.paths_for(index)

    def test_current_predecessor_rejected_before_archive_work(self):
        plan=dict(index=8,paths=mid.paths_for(8),member='result/state.pt')
        with patch.object(mid,'read',return_value={'next_index':10}),patch.object(mid,'binding') as binding:
            with self.assertRaisesRegex(ValueError,'Current predecessor'):mid.gate(plan)
            binding.assert_not_called()
        self.assertTrue(mid.eligible(8,11))

    def test_bad_identity_rejected(self):
        plan=dict(index=6,paths=mid.paths_for(6),member='result/state.pt',archive='old',source_acceptance_sha256='a',unit_id='u')
        with patch.object(mid,'read',return_value={'next_index':10}),patch.object(mid,'binding',return_value={'archive':'wrong'}):
            with self.assertRaisesRegex(ValueError,'generation'):mid.gate(plan)
        bad=copy.deepcopy(plan);bad['paths'][-1]+='.unexpected'
        with self.assertRaisesRegex(ValueError,'aliases'):mid.gate(bad)

    def test_default_cli_is_read_only(self):
        with patch.object(mid,'audit',return_value={'read_only':True}) as audit,patch.object(mid,'policy') as policy:
            mid.main(['--unit','6']);audit.assert_called_once_with(6);policy.assert_not_called()


class ReusedTransactionTests(previous_tests.ExtraTests):
    """Small-byte fixtures for the unchanged actual MultiInodePolicy used here."""


if __name__=='__main__':unittest.main()
