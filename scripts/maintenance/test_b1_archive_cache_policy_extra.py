import os
import unittest
from unittest.mock import patch
from scripts.maintenance.test_b1_archive_cache import RestoreTests
from scripts.maintenance.b1_archive_cache import restore
from scripts.maintenance.b1_archive_cache_policy_extra import MultiInodePolicy,inode_groups,paths_for,main

class ExtraTests(unittest.TestCase):
    setUp=RestoreTests.setUp
    def policy(self):
        restore(self.root,self.archive,self.plan,self.out)
        targets=[self.out/n for n in self.plan['paths']]
        data=targets[0].read_bytes()
        for p in targets[1:]:p.unlink()
        targets[1].write_bytes(data);targets[2].write_bytes(data);os.link(targets[2],targets[3])
        self.plan['original_inode_groups']=inode_groups(targets,self.plan['sha256'])
        return MultiInodePolicy(self.root,self.archive,self.plan,self.out,self.root/'policy',lambda:None)
    def test_three_inode_eviction_and_single_inode_restoration(self):
        p=self.policy()
        with p.ensure_materialized() as v:self.assertEqual(v['physical_inodes'],3)
        result=p.evict();self.assertEqual(result['total_released_raw_bytes'],3*self.plan['bytes'])
        with p.ensure_materialized() as v:self.assertEqual(v['identity']['links'],4)
        result=p.evict();self.assertEqual(result['total_released_raw_bytes'],self.plan['bytes'])
    def test_unlisted_alias_refused(self):
        p=self.policy();os.link(p.targets[1],self.root/'unlisted')
        with self.assertRaises(ValueError):p.evict()
        self.assertTrue(all(t.exists() for t in p.targets))
    def test_exact_generation_alias_boundaries(self):
        self.assertTrue(all('/unit005/' in p or '/unit006/predecessor_' in p for p in paths_for(5)))
        self.assertFalse(any('/unit006/export/' in p or '/unit007/' in p for p in paths_for(5)))
        with self.assertRaises(ValueError):paths_for(6)
    def test_cli_dry_run_no_mutation_and_invalid_release(self):
        with patch('scripts.maintenance.b1_archive_cache_policy_extra.audit',return_value={'dry_run':True}) as audited:
            main(['--unit','4']);audited.assert_called_once_with(4)
        with self.assertRaises(SystemExit):main(['--unit','4','--release-cache'])

if __name__=='__main__':unittest.main()
