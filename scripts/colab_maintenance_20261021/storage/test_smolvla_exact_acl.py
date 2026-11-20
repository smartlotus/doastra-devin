"""Native Windows ACL cases on dummy files; no grants, network or VM calls."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import smolvla_exact_acl as module


class ExactACL(unittest.TestCase):
    def setUp(self):
        self.root=Path(tempfile.mkdtemp(prefix='acl_exact_fixture_',dir=module.REPORT/'.private'))
        self.addCleanup(self.cleanup)
        self.target=self.root/module.TARGET_REL
        self.target.parent.mkdir(parents=True)
        self.target.write_text('dummy non-credential fixture')
        sid=subprocess.check_output(['whoami.exe','/user','/fo','csv','/nh']).decode(errors='replace')
        import re
        self.sid=re.search(r'S-1-\d+(?:-\d+)+',sid).group()
        self.icacls(self.target.parent,'/inheritance:r','/grant:r',
                    '*'+self.sid+':(OI)(CI)F','*S-1-5-18:(OI)(CI)F')

    def cleanup(self):
        root=self.root.resolve();root.relative_to((module.REPORT/'.private').resolve())
        if not root.name.startswith('acl_exact_fixture_'):raise ValueError('Unexpected cleanup root')
        shutil.rmtree(root)

    def icacls(self,path,*args):
        result=subprocess.run(['icacls.exe',str(path),*args,'/q'],capture_output=True,timeout=15)
        self.assertEqual(result.returncode,0,result.stderr.decode(errors='replace'))

    def call(self):return module.verify_smol_canonical(_fixture_root=self.root)

    def test_dummy_positive_reads_exact_two_targets_without_modification(self):
        before=self.target.read_bytes();proof=self.call()
        self.assertTrue(proof['verified']);self.assertFalse(proof['recursive'])
        self.assertTrue(proof['directory']['protected']);self.assertEqual(proof['canonical']['principal_count'],2)
        self.assertEqual(self.target.read_bytes(),before);self.assertEqual(proof['ACL_writes'],0)

    def test_extra_file_principal_rejected(self):
        self.icacls(self.target,'/grant','*S-1-5-32-545:R')
        with self.assertRaises(OSError):self.call()

    def test_unprotected_parent_rejected(self):
        self.icacls(self.target.parent,'/inheritance:e')
        with self.assertRaises(OSError):self.call()

    def test_missing_SYSTEM_file_principal_rejected(self):
        self.icacls(self.target,'/inheritance:r','/grant:r','*'+self.sid+':F')
        with self.assertRaises(OSError):self.call()

    def test_foreign_fixture_root_rejected_before_native_read(self):
        with self.assertRaises((ValueError,FileNotFoundError)):
            module.verify_smol_canonical(_fixture_root=module.ROOT)


if __name__=='__main__':unittest.main()
