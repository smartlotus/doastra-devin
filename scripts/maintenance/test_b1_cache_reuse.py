import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from scripts.maintenance.b1_cache_reuse import group_transaction
from scripts.maintenance.verified_hardlink_dedup import sha,ROOT


class AliasGroupTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(dir=ROOT/'.runtime');self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.source=self.root/'source';self.a=self.root/'a';self.b=self.root/'b'
        self.source.write_bytes(b'accepted immutable bytes');self.a.write_bytes(self.source.read_bytes());os.link(self.a,self.b)
        self.journal=self.root/'group.jsonl';self.expected=sha(self.source)
    def run_group(self):return group_transaction(self.root,self.source,[self.a,self.b],self.expected,self.journal)
    def test_count_one_inode_not_two_paths(self):
        result=self.run_group()
        self.assertEqual(result['released_bytes'],self.source.stat().st_size)
        self.assertTrue(os.path.samefile(self.source,self.a));self.assertTrue(os.path.samefile(self.source,self.b))
        self.assertEqual(self.run_group()['released_bytes'],0)
    def test_unlisted_alias_refuses_mutation(self):
        os.link(self.a,self.root/'third')
        with self.assertRaises(ValueError):self.run_group()
        self.assertFalse(os.path.samefile(self.source,self.a))
    def test_second_link_failure_rolls_back_both(self):
        link=os.link;calls=0
        def fail_second(*args):
            nonlocal calls
            calls+=1
            if calls==2:raise OSError('fixture link failure')
            return link(*args)
        old=self.a.stat().st_ino
        with patch('scripts.maintenance.b1_cache_reuse.os.link',side_effect=fail_second):
            with self.assertRaises(OSError):self.run_group()
        self.assertEqual(self.a.stat().st_ino,old);self.assertEqual(self.b.stat().st_ino,old)
        self.assertEqual(self.run_group()['released_bytes'],self.source.stat().st_size)
    def test_corrupt_group_refuses_mutation(self):
        self.a.write_bytes(b'bad')
        with self.assertRaises(ValueError):self.run_group()
        self.assertFalse(self.journal.exists())


if __name__=='__main__':unittest.main()
