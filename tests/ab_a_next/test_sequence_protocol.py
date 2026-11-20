"""Finite synthetic fixtures only; no native/model/restore qualification."""
from dataclasses import FrozenInstanceError, replace
import importlib.util
import json
from pathlib import Path
import sys
import unittest


SOURCE = Path(__file__).resolve().parents[2]/'research/ab_a_next/sequence_protocol.py'
spec = importlib.util.spec_from_file_location('ab_a_next_sequence_protocol', SOURCE)
p = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = p
spec.loader.exec_module(p)


def plans(age=1, *, new_actions=None, old_actions=None):
    old = p.Plan('old', 'fte6101', 20-age, 20-age,
                 tuple((.1+i*.01, -.05) for i in range(6)) if old_actions is None else old_actions)
    new = p.Plan('new', 'fte6101', 20, 20,
                 tuple((.2+i*.01, .05) for i in range(6)) if new_actions is None else new_actions)
    return old, new


def build(arm=p.COMPLETE_OLD_TAIL, age=1, **kwargs):
    old, new = plans(age)
    args = dict(run_id='synthetic', expected_source_id='fte6101', cut=20, old=old, new=new, arm=arm,
                shared_post_query_rng_sha256='a'*64)
    args.update(kwargs)
    return p.build_schedule(**args)


class SequenceTests(unittest.TestCase):
    def test_all_ages_all_three_lane_routes(self):
        for age in range(1, 6):
            m = 6-age
            for arm in [p.COMPLETE_OLD_TAIL, p.COMPLETE_NEW_PREFIX, p.NEW_FIRST_ACTION_ONLY]:
                schedule = build(arm, age)
                self.assertEqual(len(schedule.entries), 6)
                self.assertEqual(schedule.old_remaining, m)
                self.assertEqual(schedule.primary_eligible, m >= 3)
                for j, entry in enumerate(schedule.entries):
                    use_old = j<m and (arm==p.COMPLETE_OLD_TAIL or (arm==p.NEW_FIRST_ACTION_ONLY and j>0))
                    self.assertEqual((entry.control, entry.offset), (20+j, j))
                    self.assertEqual((entry.origin, entry.source_lane, entry.queried_at),
                                     ('old', age+j, 20-age) if use_old else ('new', j, 20))
                    old, new = plans(age)
                    self.assertEqual(entry.action, (old if use_old else new).actions[entry.source_lane])

    def test_m1_degeneracy_and_multilane_distinction(self):
        self.assertEqual(build(p.NEW_FIRST_ACTION_ONLY, 5).entries, build(p.COMPLETE_NEW_PREFIX, 5).entries)
        for age in (1, 2, 3):
            first, new = build(p.NEW_FIRST_ACTION_ONLY, age), build(p.COMPLETE_NEW_PREFIX, age)
            self.assertEqual(first.entries[0], new.entries[0])
            self.assertNotEqual(first.entries[1:first.old_remaining], new.entries[1:new.old_remaining])
            self.assertEqual(first.entries[first.old_remaining:], new.entries[new.old_remaining:])

    def test_absolute_query_clock_never_restarts_at_old_tail_end(self):
        for age in range(1, 6):
            s = build(age=age)
            self.assertEqual([c for c in range(20, 39) if p.query_due(s, c)], [20, 26, 32, 38])
            self.assertEqual(s.next_query_control, 26)
        with self.assertRaises(p.ProtocolError): p.query_due(build(), 19)

    def test_input_immutability_and_original_order(self):
        old, new = plans()
        with self.assertRaises(FrozenInstanceError): old.queried_at = 99
        with self.assertRaises(p.ProtocolError): p.Plan('bad', 'fte6101', 1, 1, list(old.actions))
        with self.assertRaises(p.ProtocolError): p.Plan('bad', 'fte6101', 1, 1, tuple(list(x) for x in old.actions))
        build(old=old, new=new)
        self.assertEqual(old, plans()[0]); self.assertEqual(new, plans()[1])

    def test_future_wrong_query_source_and_rng_rejected(self):
        old, new = plans()
        changes = [dict(old=replace(old, queried_at=20, available_at=20)),
                   dict(old=replace(old, queried_at=14, available_at=14)),
                   dict(new=replace(new, queried_at=21, available_at=21)),
                   dict(new=replace(new, queried_at=19, available_at=19)),
                   dict(new=replace(new, source_id='fte6102')),
                   dict(expected_source_id='fte6102'), dict(new=replace(new, plan_id='old')),
                   dict(shared_post_query_rng_sha256='not-an-identity')]
        for change in changes:
            with self.subTest(change=change), self.assertRaises(p.ProtocolError): build(**change)
        with self.assertRaises(p.ProtocolError): replace(new, available_at=21)

    def test_native_colon_plan_ids_preserved_without_relaxing_other_identities(self):
        old, new = plans()
        old = replace(old, plan_id='capture_a04-train-01:19')
        new = replace(new, plan_id='a04-train-01-t020:shared:20')
        schedule = build(old=old, new=new)
        self.assertEqual(schedule.entries[0].plan_id, old.plan_id)
        self.assertEqual(schedule.entries[-1].plan_id, new.plan_id)
        for invalid in ['../plan:20', '/plan:20', 'plan/20', 'plan\\20', 'plan\n20', 'plan\x0020', 'x'*161]:
            with self.subTest(plan_id=invalid), self.assertRaises(p.ProtocolError):
                replace(new, plan_id=invalid)
        with self.assertRaises(p.ProtocolError): replace(new, source_id='fte:6101')
        with self.assertRaises(p.ProtocolError): build(run_id='run:20')

    def test_selected_action_refusal_deferred_no_clip_no_fallback(self):
        old, new = plans(new_actions=tuple([(.2, 0.)]*3+[(.5, 0.)]+[(.2, 0.)]*2))
        s = build(p.COMPLETE_NEW_PREFIX, old=old, new=new)
        cursor = p.start(s)
        for offset in range(3):
            entry, _, status = p.next_step(s, cursor)
            self.assertEqual(status, 'READY'); self.assertEqual(entry.offset, offset)
            cursor = p.commit(s, cursor, entry)
        entry, refused, status = p.next_step(s, cursor)
        self.assertIsNone(entry); self.assertEqual(status, 'ENVELOPE_REFUSAL')
        self.assertEqual((refused.next_offset, refused.status), (3, 'REFUSED'))
        self.assertEqual(s.entries[3].action, (.5, 0.))
        # Unselected old lane zero is outside envelope, but age1 never uses it.
        old, new = plans(old_actions=tuple([(.9, 0.)]+[(.1, 0.)]*5))
        s = build(old=old, new=new)
        self.assertEqual(p.next_step(s, p.start(s))[2], 'READY')

    def test_previous_hold_requires_native_flag_and_correct_identity(self):
        previous = p.PreviousAction('fte6101', 19, (.15, .01))
        with self.assertRaises(p.ProtocolError): build(p.NOOP_OR_PREVIOUS_ACTION, previous=previous)
        with self.assertRaises(p.ProtocolError): build(p.NOOP_OR_PREVIOUS_ACTION, native_previous_action_allowed=True,
                                                    previous=replace(previous, control=18))
        s = build(p.NOOP_OR_PREVIOUS_ACTION, previous=previous, native_previous_action_allowed=True)
        self.assertTrue(all(x.action==previous.action and x.previous_control==19 and x.source_lane is None for x in s.entries))
        refused = build(p.NOOP_OR_PREVIOUS_ACTION, previous=replace(previous, action=(.7, .01)), native_previous_action_allowed=True)
        self.assertEqual(p.next_step(refused, p.start(refused))[2], 'ENVELOPE_REFUSAL')

    def test_scoped_stop_serialized_resume_and_committed_prefix_not_repeated(self):
        s = build()
        cursor, seen = p.start(s), []
        for boundary in range(6):
            self.assertEqual(p.next_step(s, cursor, stop_run_id='another-run')[2], 'READY')
            _, paused, status = p.next_step(s, cursor, stop_run_id=s.run_id)
            self.assertEqual(status, 'PAUSED')
            self.assertEqual(paused.next_offset, boundary)
            cursor = p.resume(s, p.restore_cursor(s, json.loads(json.dumps(paused.to_dict()))))
            entry, _, _ = p.next_step(s, cursor); seen.append(entry.control)
            cursor = p.commit(s, cursor, entry)
            with self.assertRaises(p.ProtocolError): p.commit(s, cursor, entry)
        self.assertEqual(seen, list(range(20, 26)))
        self.assertEqual(p.next_step(s, cursor)[2], 'COMPLETE')

    def test_cursor_rejects_other_schedule_and_modified_content(self):
        s = build(); cursor = p.start(s)
        with self.assertRaises(p.ProtocolError): p.next_step(build(p.COMPLETE_NEW_PREFIX), cursor)
        with self.assertRaises(p.ProtocolError): p.restore_cursor(s, dict(cursor.to_dict(), schedule_digest='b'*64))
        with self.assertRaises(p.ProtocolError): p.next_step(replace(s, cut=21), cursor)
        with self.assertRaises(p.ProtocolError): p.restore_cursor(s, dict(cursor.to_dict(), next_offset=6))


if __name__ == '__main__':
    unittest.main()
