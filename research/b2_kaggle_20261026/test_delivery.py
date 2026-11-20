import copy
import json
from pathlib import Path
import unittest
from .diagnostic import diagnose
from .intake import receive, sha

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT/'.runtime/b1_confirmed_bootstrap_20261024/private_run001/STUDENT_RESULT.tar'
ACCEPTANCE = ROOT/'reports/b1_confirmed_bootstrap_20261024/run001/FINAL_ACCEPTANCE_RECOVERED.json'
SPEC = dict(max_steps=240, control_hz=10, cube_half_size=.012, lift_height=.03,
            max_linear_speed=.025, max_angular_speed=.5, stable_seconds=.5,
            place_tolerance=.018, retreat_distance=.045)


def fixture(n=5):
    a = dict(action=[[0., 0., 0., 0.] for _ in range(n)],
             time=[.5+i*.1 for i in range(n+1)],
             object_pose=[[0., 0., .05] for _ in range(n+1)],
             goal_pose=[[0., 0., .012] for _ in range(n+1)],
             ee_pose=[[0., 0., .05] for _ in range(n+1)])
    for k in ('linear_speed', 'angular_speed'):
        a[k] = [0.]*(n+1)
    for k in ('fixed_contact', 'moving_contact'):
        a[k] = [True]*(n+1)
    for k in ('table_contact', 'jaw_open'):
        a[k] = [False]*(n+1)
    e = dict(source='student', split='development', accepted_controls=n,
             step_attempts=n, student_selects=n, rejected=None, full_success=False)
    return a, e


class DeliveryTests(unittest.TestCase):
    def test_real_source_receipt_only_no_diagnosis(self):
        r = receive(ARCHIVE, ACCEPTANCE, sha(ACCEPTANCE))
        self.assertEqual(r['episode']['accepted_controls'], 240)
        self.assertEqual(r['new_diagnostic_units'], 0)
        self.assertFalse(r['launchable'])

    def test_failed_archive_same_filename_is_rejected(self):
        wrong = ROOT/'.runtime/b1_formal30_20261024/private_run001/STUDENT_RESULT.tar'
        with self.assertRaisesRegex(ValueError, 'ARCHIVE_BYTES'):
            receive(wrong, ACCEPTANCE, sha(ACCEPTANCE))

    def test_wrong_acceptance_digest(self):
        with self.assertRaisesRegex(ValueError, 'ACCEPTANCE_IDENTITY'):
            receive(ARCHIVE, ACCEPTANCE, '0'*64)

    def test_four_vs_five_and_input_immutable(self):
        a, e = fixture(4)
        before = copy.deepcopy(a)
        self.assertFalse(diagnose(a, e, SPEC)['stable_lift5'])
        self.assertEqual(a, before)
        a, e = fixture(5)
        self.assertTrue(diagnose(a, e, SPEC)['stable_lift5'])

    def test_frame_zero_not_history(self):
        a, e = fixture()
        a['fixed_contact'][1:] = [False]*5
        self.assertFalse(diagnose(a, e, SPEC)['historical_lifted'])

    def test_missing_truth_unknown(self):
        a, e = fixture()
        del a['moving_contact']
        self.assertEqual(diagnose(a, e, SPEC)['stable_lift5'], 'UNKNOWN')

    def test_bad_clock_unknown(self):
        a, e = fixture()
        a['time'][3] += .01
        self.assertEqual(diagnose(a, e, SPEC)['status'], 'UNKNOWN')

    def test_wrong_split_rejected(self):
        a, e = fixture()
        e['split'] = 'train'
        with self.assertRaisesRegex(ValueError, 'SPLIT'):
            diagnose(a, e, SPEC)

    def test_training_loss_not_trajectory(self):
        _, e = fixture()
        with self.assertRaisesRegex(ValueError, 'N_ACTIONS'):
            diagnose({'loss': .001, 'checkpoint': 'weights.pt'}, e, SPEC)

    def test_rejected_candidate_not_added(self):
        a, e = fixture()
        e.update(rejected={'candidate': [1., 0., 0., 0.]}, step_attempts=6, student_selects=6)
        self.assertEqual(diagnose(a, e, SPEC)['steps'], 5)
        a['action'].append([1., 0., 0., 0.])
        with self.assertRaisesRegex(ValueError, 'N_ACTIONS'):
            diagnose(a, e, SPEC)

    def test_original_success_disagreement_rejected(self):
        a, e = fixture()
        e['full_success'] = True
        with self.assertRaisesRegex(ValueError, 'PARENT_SUCCESS'):
            diagnose(a, e, SPEC)


if __name__ == '__main__':
    unittest.main()
