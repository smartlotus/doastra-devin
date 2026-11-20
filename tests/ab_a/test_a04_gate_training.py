"""Gate input checks exercise paired labels without training on the host."""
from copy import deepcopy
import unittest

from research.ab_a.a04_gate_training import training_data
from research.ab_a.a04_pair_data import FEATURE_FIELDS, FEATURE_SCHEMA


class GateTrainingDataTests(unittest.TestCase):
    def setUp(self):
        self.slots = [dict(cut_id=f'cut{i}', root_id=f'root{i}') for i in range(3)]
        self.spec = dict(run_id='bound', binding='fixed', slots=self.slots,
            training=dict(fit_roots=['root0', 'root2'], validation_roots=['root1']))
        rows = []
        for slot in self.slots:
            rows.append(dict(slot=slot, features=[0]*len(FEATURE_FIELDS), label=-1,
                cut_identity=dict(slot=slot), missing_reasons=[], branches={
                    'continue': dict(committed=True, status='SUCCESS', full_success=True),
                    'replace': dict(committed=True, status='VALID_POLICY_FAILURE', full_success=False),
                }))
        self.labels = dict(run_id='bound', binding='fixed', feature_schema=FEATURE_SCHEMA,
                           feature_fields=FEATURE_FIELDS, rows=rows)

    def test_missing_labels_are_excluded_without_removing_the_planned_slot(self):
        self.labels['rows'][2].update(label=None, missing_reasons=['replace:TECHNICAL_UNKNOWN'])
        data = training_data(self.spec, self.labels)
        self.assertEqual([row[0] for row in data['fit']], ['cut0'])
        self.assertEqual([row[0] for row in data['validation']], ['cut1'])
        self.labels['rows'].pop()
        with self.assertRaisesRegex(ValueError, 'denominator'):
            training_data(self.spec, self.labels)

    def test_fit_labels_must_match_committed_full_outcomes(self):
        altered = deepcopy(self.labels)
        altered['rows'][0]['label'] = 1
        with self.assertRaisesRegex(ValueError, 'native paired outcomes'):
            training_data(self.spec, altered)
        altered = deepcopy(self.labels)
        altered['rows'][0]['branches']['replace']['committed'] = False
        with self.assertRaisesRegex(ValueError, 'committed full outcomes'):
            training_data(self.spec, altered)

    def test_root_leakage_is_rejected(self):
        self.spec['training']['validation_roots'].append('root0')
        with self.assertRaisesRegex(ValueError, 'split by root'):
            training_data(self.spec, self.labels)


if __name__ == '__main__':
    unittest.main()
