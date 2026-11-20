"""Synthetic tests for the pre-registered temporal-response classifier.

Each test constructs predictions that must land in exactly one branch of the frozen
prediction table, so a classifier that always returns one label fails.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from research.b2_kaggle_20261026.student_fit063.analysis003 import score_temporal as st

EPISODES = ['ep%02d' % i for i in range(30)]
OPEN_CLOSE = (-2, -1, 0, 1, 2)
CLOSE_OPEN = (-1, 0, 1)


def build(oc_values, co_values, uniform_value):
    """oc_values/co_values: callables (episode, offset) -> gripper prediction."""
    requests, predictions = [], []
    for episode in EPISODES:
        for offset in OPEN_CLOSE:
            requests.append({'episode_id': episode, 'frame': 23 + offset,
                             'group': 'open_close_window',
                             'reasons': ['open_close_flip%+d' % offset]})
            predictions.append({'episode_id': episode, 'frame': 23 + offset,
                                'prediction': [0.0, 0.0, 0.0, oc_values(episode, offset)],
                                'target': [0.0, 0.0, 0.0, 1.0]})
        for offset in CLOSE_OPEN:
            requests.append({'episode_id': episode, 'frame': 67 + offset,
                             'group': 'close_open_window',
                             'reasons': ['close_open_flip%+d' % offset]})
            predictions.append({'episode_id': episode, 'frame': 67 + offset,
                                'prediction': [0.0, 0.0, 0.0, co_values(episode, offset)],
                                'target': [0.0, 0.0, 0.0, -1.0]})
        requests.append({'episode_id': episode, 'frame': 0, 'group': 'uniform_sample',
                         'reasons': ['uniform_20261029']})
        predictions.append({'episode_id': episode, 'frame': 0,
                            'prediction': [0.0, 0.0, 0.0, uniform_value],
                            'target': [0.0, 0.0, 0.0, 0.0]})
    return requests, predictions


class ClassifierTests(unittest.TestCase):
    def test_c_narrow_branch(self):
        # New command already present one frame early and saturated at that frame.
        requests, predictions = build(lambda e, o: 1.0 if o >= -1 else -1.0,
                                      lambda e, o: -1.0 if o >= -1 else 1.0, 0.0)
        result = st.score(requests, predictions, {})
        self.assertEqual(result['verdict'], 'C_NARROW_STUDENT_CAN_RESOLVE')
        self.assertEqual(result['evidence']['crossing_at_flip_minus_1_fraction'], 1.0)
        self.assertEqual(result['evidence']['saturation_within_3_fraction'], 1.0)

    def test_e_branch(self):
        # Hedged output: never reaches the new sign and never saturates either way.
        requests, predictions = build(lambda e, o: -0.3, lambda e, o: 0.3, 0.10)
        result = st.score(requests, predictions, {})
        self.assertEqual(result['verdict'], 'E_OBSERVATION_CEILING')
        self.assertEqual(result['evidence']['crossing_outside_minus2_to_plus3_fraction'], 1.0)
        self.assertEqual(result['evidence']['saturation_absent_or_later_than_5_fraction'], 1.0)

    def test_class_specific_branch(self):
        requests, predictions = build(lambda e, o: 1.0 if o <= -1 else -1.0,
                                      lambda e, o: 1.0, 0.50)
        result = st.score(requests, predictions,
                          {'interior_opening_mae': 0.7, 'interior_closing_mae': 0.05})
        self.assertEqual(result['verdict'], 'CLASS_SPECIFIC_DEFICIT')

    def test_indistinguishable_branch(self):
        requests, predictions = build(lambda e, o: -1.0 if o < 0 else 1.0,
                                      lambda e, o: 1.0 if o < 0 else -1.0, 0.45)
        result = st.score(requests, predictions, {})
        self.assertEqual(result['verdict'], 'INDISTINGUISHABLE_STOP_THIS_VERSION')

    def test_missing_prediction_is_refused(self):
        requests, predictions = build(lambda e, o: -1.0 if o <= -1 else 1.0,
                                      lambda e, o: 1.0 if o <= -1 else -1.0, 0.0)
        with self.assertRaisesRegex(ValueError, 'missing prediction'):
            st.score(requests, predictions[:-1], {})

    def test_uniform_mae_uses_the_third_dimension_only(self):
        self.assertAlmostEqual(st.gripper_mae([
            {'prediction': [9, 9, 9, 0.25], 'target': [0, 0, 0, 0.0]}]), 0.25)


if __name__ == '__main__':
    unittest.main()
