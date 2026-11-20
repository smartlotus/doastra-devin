"""Saved-unit orchestration tests; no model, CUDA or simulator constructed."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from research.skill_recovery import common
from research.control_induced_transfer import campaign as m
from research.control_induced_transfer.runtime import Ledger,Paused,commit


class CampaignTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(dir=common.ROOT/'.runtime',prefix='transfer_orchestration_')
        self.root=Path(self.tmp.name);self.patch=patch.object(common,'ROOT',self.root);self.patch.start()
        self.run=self.root/'run';self.cfg={'digest':'fixture','root_ids':{'recovery':[1,2],'finishing_sentinel':[3]},
            'endpoints':{f'control_{s}':{'sha256':str(s)} for s in m.SEEDS},'excluded_initial_state_sha256':[]}
        self.ledger=Ledger(self.run,'fixture',{'controls':20,'resets':10,'restores':10,'queries':10})
    def tearDown(self):self.patch.stop();self.tmp.cleanup()
    def source(self,seed,purpose,root,success=False,cut=None):
        key=m.source_key(seed,purpose,root)
        commit(self.run,'sources',key,{'cut_step':cut,'success':success},{})
        if cut is not None:commit(self.run,'cuts',key,{'step':cut},{'integration':np.ones(2)})
        return key
    def fill(self):
        for seed in m.SEEDS:
            self.source(seed,'recovery',1,False,300)
            self.source(seed,'recovery',2,True,None)
            self.source(seed,'finishing_sentinel',3,True,360)
    def test_control_eventual_success_is_not_excluded_from_recovery(self):
        self.source(6101,'recovery',1,True,300)
        self.assertEqual(len(m.selected(self.run,self.cfg,6101,'recovery')),1)
    def test_finishing_membership_requires_control_success(self):
        self.source(6101,'finishing_sentinel',3,False,300)
        self.assertEqual(m.selected(self.run,self.cfg,6101,'finishing_sentinel'),[])
    def test_seal_requires_all_source_work_and_no_candidate(self):
        with self.assertRaisesRegex(ValueError,'cannot seal'):m.seal_pools(self.run,self.cfg)
        self.fill();seal=m.seal_pools(self.run,self.cfg)
        self.assertFalse(seal['candidate_outcomes_used_for_selection'])
        self.assertEqual(seal,m.seal_pools(self.run,self.cfg))
        self.assertEqual(len(seal['source_files']),20)
    def test_source_tampering_cannot_be_resealed(self):
        self.fill();seal=m.seal_pools(self.run,self.cfg)
        p=self.run/next(iter(seal['source_files']));p.write_bytes(p.read_bytes()+b' ')
        with self.assertRaisesRegex(ValueError,'changed'):m.seal_pools(self.run,self.cfg)
    def test_missing_candidate_is_incomplete_not_failure(self):
        self.fill();seal=m.seal_pools(self.run,self.cfg)
        with self.assertRaisesRegex(ValueError,'incomplete'):m.reading(self.run,self.cfg,seal)
    def test_resume_skips_all_committed_sources_without_loading_model(self):
        self.fill()
        def forbidden(*a):raise AssertionError('completed source should not construct GPU object')
        seal=m.collect_sources(self.run,self.cfg,self.ledger,forbidden,forbidden,forbidden)
        self.assertEqual(len(seal['pools']['6101']['recovery']),1)
        self.assertEqual(self.ledger.state['resets'],0)
    def test_pause_stops_before_new_source_reset(self):
        self.ledger.save();(self.run/'STOP').write_text('manual')
        def forbidden(*a):raise AssertionError('STOP must precede GPU creation')
        with self.assertRaises(Paused):m.collect_sources(self.run,self.cfg,self.ledger,forbidden,forbidden,forbidden)
        self.assertEqual(self.ledger.state['resets'],0)


if __name__=='__main__':unittest.main()
