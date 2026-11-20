"""A04 time alignment and full-outcome pairing with synthetic data only."""
from dataclasses import replace
import unittest

from research.ab_a.a04_pair_data import (BranchOutcome, CutIdentity, CutSlot, FEATURE_FIELDS,
                                         aligned_features, grouped_labels, paired_label)
from research.ab_a.interface import AdoptionAction, PlanSpec
from research.ab_a.proposals import ObservationWindow, PolicyFrame


class PairDataTests(unittest.TestCase):
    def setUp(self):
        self.slot = CutSlot('cut-a', 'root-a', 0, 7, 6101, 'fte6101')
        self.cut = CutIdentity(self.slot, 'a'*64, 'b'*64, 'c'*64, 'd'*64)
        self.window = ObservationWindow(PolicyFrame(6, (b'a', b'b'), (1., 2., 3., 4., 5.)),
                                        PolicyFrame(7, (b'c', b'd'), (6., 7., 8., 9., 10.)))
        self.old = PlanSpec('old', 4, 4, tuple((.1+i*.01, .02) for i in range(6)), 'fte6101')
        self.new = PlanSpec('new', 6, 7, tuple((.2+i*.01, .03) for i in range(6)), 'fte6101')

    def test_xy_lanes_are_aligned_to_same_absolute_control_and_masked_after_expiry(self):
        vector = aligned_features(self.window, previous_action_xy=(.12, .02), old=self.old, new=self.new)
        features = dict(zip(FEATURE_FIELDS, vector, strict=True))
        self.assertEqual(vector[:12], (1., 2., 3., 4., 5., 6., 7., 8., 9., 10., .12, .02))
        self.assertEqual(features['old.t_plus_0.x_m'], self.old.actions[3][0])
        self.assertEqual(features['new.t_plus_0.x_m'], self.new.actions[1][0])
        self.assertEqual(features['old.t_plus_2.mask'], 1.)
        self.assertEqual([features['old.t_plus_3.'+key] for key in ('x_m', 'y_m', 'mask')], [0., 0., 0.])
        self.assertEqual(features['new.t_plus_4.x_m'], self.new.actions[5][0])
        self.assertEqual(features['new.t_plus_5.mask'], 0.)
        self.assertEqual(vector[-4:], (3., 3., 1., 5.))

    def test_rejects_expired_unavailable_or_missing_deployment_input(self):
        for old, new, xy in ((replace(self.old, queried_at=1, available_at=1), self.new, (.12, .02)),
                             (self.old, replace(self.new, available_at=8), (.12, .02)),
                             (self.old, replace(self.new, source_id='other'), (.12, .02)),
                             (self.old, self.new, None), (self.old, self.new, (.12, float('nan')))):
            with self.subTest(old=old, new=new, xy=xy), self.assertRaises(ValueError):
                aligned_features(self.window, previous_action_xy=xy, old=old, new=new)
        with self.assertRaises(TypeError):
            aligned_features(self.window, previous_action_xy=(.12, .02), old=self.old, new=self.new, success=True)

    def outcome(self, action, success, **kwargs):
        return BranchOutcome(self.cut, action, 'SUCCESS' if success else 'VALID_POLICY_FAILURE',
                             kwargs.get('committed', True), success)

    def test_label_is_replace_minus_continue_including_ties(self):
        for keep, swap, expected in ((False, True, 1), (True, False, -1), (False, False, 0), (True, True, 0)):
            row = paired_label(self.slot, self.cut,
                continue_outcome=self.outcome(AdoptionAction.CONTINUE, keep),
                replace_outcome=self.outcome(AdoptionAction.REPLACE, swap))
            self.assertEqual(row.label, expected)
            self.assertEqual(row.missing_reasons, ())

    def test_uncommitted_missing_and_invalid_outcomes_never_form_labels(self):
        keep = self.outcome(AdoptionAction.CONTINUE, True)
        for status in ('TECHNICAL_UNKNOWN', 'INVALID_INITIAL', 'NOT_RUN'):
            row = paired_label(self.slot, self.cut, continue_outcome=keep,
                replace_outcome=BranchOutcome(self.cut, AdoptionAction.REPLACE, status, True, reason='saved reason'))
            self.assertIsNone(row.label)
            self.assertEqual(row.missing_reasons, (f'replace:{status}:saved reason',))
        row = paired_label(self.slot, self.cut, continue_outcome=keep,
                           replace_outcome=self.outcome(AdoptionAction.REPLACE, True, committed=False))
        self.assertIsNone(row.label)
        self.assertEqual(row.missing_reasons, ('replace:UNCOMMITTED',))
        row = paired_label(self.slot, self.cut, continue_outcome=keep)
        self.assertIsNone(row.label)
        self.assertIn('replace:MISSING_BRANCH', row.missing_reasons)
        with self.assertRaises(ValueError):
            BranchOutcome(self.cut, AdoptionAction.REPLACE, 'LOCAL_DISTANCE_IMPROVED', True, True)

    def test_foreign_native_queue_rng_source_or_head_cannot_pair(self):
        keep = self.outcome(AdoptionAction.CONTINUE, True)
        swap = self.outcome(AdoptionAction.REPLACE, False)
        mismatches = [replace(self.cut, **{key: 'e'*64}) for key in (
            'native_sha256', 'queue_sha256', 'rng_sha256', 'source_sha256')]
        mismatches.append(replace(self.cut, slot=replace(self.slot, head=6102)))
        for foreign in mismatches:
            with self.subTest(foreign=foreign), self.assertRaisesRegex(ValueError, 'identity'):
                paired_label(self.slot, self.cut, continue_outcome=keep, replace_outcome=replace(swap, cut=foreign))
        with self.assertRaisesRegex(ValueError, 'intervention'):
            paired_label(self.slot, self.cut, continue_outcome=swap, replace_outcome=keep)

    def test_grouping_keeps_frozen_root_order_and_unavailable_slots(self):
        second = replace(self.slot, cut_id='cut-b', root_id='root-b', order=1)
        third = replace(self.slot, cut_id='cut-c', control=19, order=2)
        planned = (self.slot, second, third)
        groups = grouped_labels(planned, [paired_label(third, None, cut_missing_reason='EARLY_NATIVE_SUCCESS')])
        self.assertEqual(list(groups), ['root-a', 'root-b'])
        self.assertEqual([r.slot.cut_id for r in groups['root-a']], ['cut-a', 'cut-c'])
        self.assertIn('CUT_UNAVAILABLE', groups['root-b'][0].missing_reasons)
        self.assertIn('EARLY_NATIVE_SUCCESS', groups['root-a'][1].missing_reasons)
        with self.assertRaisesRegex(ValueError, 'frozen order'):
            grouped_labels(reversed(planned), [])


if __name__ == '__main__':
    unittest.main()
