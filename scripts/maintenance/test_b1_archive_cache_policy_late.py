import unittest
from unittest.mock import patch
from scripts.maintenance import b1_archive_cache_policy_late as late
from scripts.maintenance import test_b1_archive_cache_policy_extra as old


class LateTests(unittest.TestCase):
    def test_milestone_and_current_excluded(self):
        names=late.paths_for(9)
        self.assertEqual(len(names),4)
        self.assertTrue(names[0].endswith('unit009/export/state.pt'))
        self.assertTrue(all('unit010/predecessor_' in name for name in names[1:]))
        self.assertFalse(any('unit010/export' in name or 'unit011/' in name for name in names))
        for index in (0,1,8,10,11,True):
            with self.assertRaises(ValueError):late.paths_for(index)

    def test_conservative_gate_and_bad_identity(self):
        plan=dict(index=9,paths=late.paths_for(9),member='result/state.pt',archive='old')
        with patch.object(late,'read',return_value={'next_index':11}),patch.object(late,'binding') as bind:
            with self.assertRaisesRegex(ValueError,'Current predecessor'):late.gate(plan)
            bind.assert_not_called()
        self.assertTrue(late.eligible(9,12))
        with patch.object(late,'read',return_value={'next_index':12}),patch.object(late,'binding',return_value={'archive':'changed'}):
            with self.assertRaisesRegex(ValueError,'generation'):late.gate(plan)

    def test_default_cli_read_only(self):
        with patch.object(late,'audit',return_value={'readonly':True}) as audit,patch.object(late,'policy') as policy:
            late.main(['--unit','9']);audit.assert_called_once_with(9);policy.assert_not_called()


class TinyInheritedTransactionTests(unittest.TestCase):
    setUp=old.ExtraTests.setUp
    policy=old.ExtraTests.policy
    test_three_inode_eviction_and_single_inode_restoration=old.ExtraTests.test_three_inode_eviction_and_single_inode_restoration
    test_unlisted_alias_refused=old.ExtraTests.test_unlisted_alias_refused


if __name__=='__main__':unittest.main()
