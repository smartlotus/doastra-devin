"""Independently verify the frozen analysis003 request plan.

Re-derives the expected (episode, frame) set from the frozen label distribution and the
seeded uniform draw, instead of replaying the builder, then compares it with the committed
plan. Also pins the plan hash, the scope member hashes and a red control that proves the
hash check is load-bearing.
"""
import hashlib
import json
import pathlib
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[4]
PLAN = ROOT / 'reports/b2_kaggle_20261026/student_fit063/analysis003/REQUESTS.json'
LABELS = ROOT / 'reports/b2_gripper_diagnosis_20261029/analysis001/LABEL_DISTRIBUTION.json'
SCOPE = ROOT / 'reports/b2_kaggle_20261026/student_forward066/SCOPE_PREPARED_004.json'
PINNED_PLAN_SHA = 'a26c5642eecd6b35501a34cf569d98d73f566035eab2d4204b63a15844e030ce'
PINNED_RAW_FILE_SHA = 'ecf6df865efb99f7d0852b8650f42570a6fd90b1557f0cc71a9b0e26b230bd1a'
WORKER_FIELDS = {'sample_id', 'sample_sha256', 'known_goal_xy', 'past_accepted_action_range',
                 'history_end_exclusive', 'chunk_target_frames', 'chunk_padding_count',
                 'immediate_teacher_action', 'action_chunk', 'root', 'source_members'}


def plan_digest(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True,
                                     separators=(',', ':')).encode('utf-8')).hexdigest()


class PlanTests(unittest.TestCase):
    def setUp(self):
        self.plan = json.loads(PLAN.read_text(encoding='utf-8'))
        self.rows = self.plan['requests']
        self.episodes = json.loads(LABELS.read_text(encoding='utf-8'))['frozen_training_array']['per_episode']

    def test_counts_uniqueness_and_bounds(self):
        self.assertEqual(len(self.rows), 300)
        groups = {}
        for row in self.rows:
            groups[row['group']] = groups.get(row['group'], 0) + 1
        self.assertEqual(groups, {'open_close_window': 150, 'close_open_window': 90,
                                  'uniform_sample': 60})
        keys = [(r['episode_id'], r['frame']) for r in self.rows]
        self.assertEqual(len(keys), len(set(keys)))
        bounds = {e['episode_id']: e['denominator_frames'] for e in self.episodes}
        for row in self.rows:
            self.assertTrue(0 <= row['frame'] < bounds[row['episode_id']], row)

    def test_flip_rows_are_exactly_the_frozen_offsets(self):
        expected = set()
        for episode in self.episodes:
            first, second = episode['change_frames']
            for offset in (-2, -1, 0, 1, 2):
                expected.add((episode['episode_id'], first + offset))
            for offset in (-1, 0, 1):
                expected.add((episode['episode_id'], second + offset))
        actual = {(r['episode_id'], r['frame']) for r in self.rows
                  if r['group'] != 'uniform_sample'}
        self.assertEqual(actual, expected)
        self.assertEqual(len(expected), 240)

    def test_uniform_rows_come_from_the_seeded_draw(self):
        used = {(r['episode_id'], r['frame']) for r in self.rows if r['group'] != 'uniform_sample'}
        index = [(e['episode_id'], frame) for e in self.episodes
                 for frame in range(e['denominator_frames'])]
        self.assertEqual(len(index), 2683)
        available = [pair for pair in index if pair not in used]
        picks = np.random.default_rng(20261029).choice(len(available), size=60, replace=False)
        picks.sort()
        expected = {available[int(i)] for i in picks}
        actual = {(r['episode_id'], r['frame']) for r in self.rows
                  if r['group'] == 'uniform_sample'}
        self.assertEqual(actual, expected)
        self.assertEqual(self.plan['counts']['excluded_flip_frames'], 240)
        self.assertEqual(len(available), 2683 - 240)

    def test_rows_carry_every_field_the_worker_consumes(self):
        for row in self.rows:
            self.assertTrue(WORKER_FIELDS <= set(row), row.get('sample_id'))
            self.assertEqual(len(row['immediate_teacher_action']), 4)
            self.assertEqual(len(row['action_chunk']), len(row['chunk_target_frames']))
            self.assertEqual(row['chunk_padding_count'], 16 - len(row['chunk_target_frames']))
            self.assertEqual(row['sample_sha256'],
                             hashlib.sha256(json.dumps(
                                 {k: v for k, v in row.items() if k != 'sample_sha256'},
                                 sort_keys=True, separators=(',', ':'),
                                 allow_nan=False).encode()).hexdigest())

    def test_raw_file_hash_is_pinned_for_the_scope_binding(self):
        """The scope binds raw bytes; the worker binds canonical JSON. Both are pinned."""
        raw = PLAN.read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), PINNED_RAW_FILE_SHA)
        self.assertNotEqual(PINNED_RAW_FILE_SHA, PINNED_PLAN_SHA,
                            'the two bindings must not be conflated')
        self.assertEqual(self.plan.get('plan_sha256'), None)

    def test_document_hash_is_pinned_and_tamper_evident(self):
        """The worker binds sha(whole document), so that is what this pins."""
        whole = hashlib.sha256(json.dumps(self.plan, sort_keys=True, separators=(',', ':'),
                                          allow_nan=False).encode('utf-8')).hexdigest()
        self.assertEqual(whole, PINNED_PLAN_SHA)
        self.assertNotIn('plan_sha256', self.plan,
                         'the plan must not store a hash of itself')
        tampered = json.loads(json.dumps(self.plan))
        tampered['requests'][0]['frame'] += 1
        changed = hashlib.sha256(json.dumps(tampered, sort_keys=True, separators=(',', ':'),
                                            allow_nan=False).encode('utf-8')).hexdigest()
        self.assertNotEqual(changed, PINNED_PLAN_SHA, 'the hash check must not be vacuous')

    def test_every_member_hash_matches_the_frozen_scope(self):
        scope = json.loads(SCOPE.read_text(encoding='utf-8'))['input_member_sha256']
        pairs = 0
        unique = set()
        for row in self.rows:
            for entry in row['source_members'].values():
                key = 'deployment/' + entry['path']
                self.assertIn(key, scope)
                self.assertEqual(scope[key], entry['sha256'], key)
                pairs += 1
                unique.add(key)
        self.assertEqual(pairs, 1200)
        self.assertEqual(len(unique), 120)

    def test_plan_declares_itself_unlaunched(self):
        self.assertEqual(self.plan['status'], 'PREPARED_ONLY_NO_MODEL_EXECUTED')
        self.assertEqual(self.plan['identity']['model_id'], 'dose30_seed886101')
        self.assertEqual(self.plan['budget']['max_new_model_queries'], 300)
        self.assertEqual(self.plan['budget']['max_new_H16_chunks'], 300)
        self.assertEqual(self.plan['budget']['wall_seconds_cap'], 900)
        self.assertEqual(self.plan['budget']['retries'], 0)


if __name__ == '__main__':
    unittest.main()
