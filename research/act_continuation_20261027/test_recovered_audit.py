import copy
import json
import unittest
from . import recovered_audit as a
from . import integration as m
from .recovery_readonly import identities, checked_row


class RecoveredTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw=a.members(m.REPORT/'provider_readback001/1/ORIGINAL.bin',a.EPISODE_FILES)
        cls.plan=json.loads((m.ROOT/'reports/act_eval_resume_20261024/RESTORE_PLAN_001.json').read_bytes())
        _,expected=identities()
        listing=json.loads((m.REPORT/'provider_listing001/LISTING.private.json').read_bytes())
        cls.listed={r['file_id']:r for row in listing['files'] if (r:=checked_row(row,expected))}

    def check(self,raw):
        return a.episode(raw,self.plan['next_unit'],self.plan['contract'],self.listed)

    def test_original_real_archive(self):
        self.assertEqual(self.check(self.raw)['outcome'],'FAILURE')

    def test_changed_result_counter_refused(self):
        raw=dict(self.raw); value=json.loads(raw['RESULT.json']); value['counters']['query_entered']=1
        raw['RESULT.json']=json.dumps(value).encode()
        with self.assertRaises(ValueError):self.check(raw)

    def test_changed_initial_pixels_claim_refused(self):
        raw=dict(self.raw); value=json.loads(raw['RESULT.json']); value['initial_pixels_sha256']='0'*64
        raw['RESULT.json']=json.dumps(value).encode()
        with self.assertRaises(ValueError):self.check(raw)

    def test_changed_checkpoint_refused(self):
        raw=dict(self.raw); value=json.loads(raw['RESULT.json']); value['identity']['checkpoint_sha256']='0'*64
        raw['RESULT.json']=json.dumps(value).encode()
        with self.assertRaises(ValueError):self.check(raw)

    def test_pose_summary_cannot_conceal_changed_position(self):
        raw=dict(self.raw); value=json.loads(raw['TRAJECTORY.json'])
        value['states'][-1]['block_xy'][0]+=0.1
        raw['TRAJECTORY.json']=json.dumps(value).encode()
        with self.assertRaises(ValueError):self.check(raw)

    def test_action_with_matching_trace_still_must_denormalize(self):
        raw=dict(self.raw); value=json.loads(raw['TRAJECTORY.json'])
        value['trace'][0]['action_xy_m'][0]+=0.1
        value['actions'][0][0]=float(a.np.float32(value['trace'][0]['action_xy_m'][0]))
        raw['TRAJECTORY.json']=json.dumps(value).encode()
        with self.assertRaises(ValueError):self.check(raw)

    def test_nonfinite_state_refused(self):
        raw=dict(self.raw); value=json.loads(raw['TRAJECTORY.json'])
        value['states'][-1]['qvel'][0]=float('nan')
        raw['TRAJECTORY.json']=json.dumps(value).encode()
        with self.assertRaises(ValueError):self.check(raw)


if __name__=='__main__':unittest.main()
