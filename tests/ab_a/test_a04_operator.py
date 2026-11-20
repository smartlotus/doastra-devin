"""A04 acceptance distinguishes complete qualification from a retained failure."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import unittest

# Bind the task-owned package before legacy provider helpers add the root checkout.
from research.ab_a import a04_pair_data, a04_gate_training, a04_native_pairs

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'research/ab_a'))
import operate_a04_pair as operator


class A04OperatorTests(unittest.TestCase):
    def setUp(self):
        counts = dict(controls=25, capture_controls=7, branch_controls=18, physics_steps=1250,
                      resets=1, restores=2, renders=28, active_queries=8, shadow_queries=0, optimizer_updates=0)
        self.spec = dict(run_id=operator.RUN_ID, binding='fixed', mode='RESTORE_QUALIFICATION', limits=counts.copy(), active_seconds=1800)
        self.result = dict(run_id=operator.RUN_ID, binding='fixed', mode='RESTORE_QUALIFICATION',
            automatic_replay=False, status=operator.QUALIFIED, cloud_failure=None, active_seconds=1,
            counts=dict(run_id=operator.RUN_ID, binding='fixed', pending=None, counts=counts),
            worker=dict(compared_controls=9, trace_sha256='a'*64))

    def test_qualification_requires_exact_counts_and_no_pending_effect(self):
        operator.validate_storage_result(self.result, self.spec)
        changed = deepcopy(self.result)
        changed['counts']['pending'] = 'restore'
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            operator.validate_storage_result(changed, self.spec)
        changed['status'] = 'A04_INCOMPLETE'
        operator.validate_storage_result(changed, self.spec)

    def test_budget_and_source_drift_are_rejected_before_storage_acceptance(self):
        changed = deepcopy(self.result)
        changed['counts']['counts']['controls'] = 26
        with self.assertRaisesRegex(ValueError, 'cap'):
            operator.validate_storage_result(changed, self.spec)
        changed = deepcopy(self.result)
        changed['binding'] = 'other'
        with self.assertRaisesRegex(ValueError, 'identity'):
            operator.validate_storage_result(changed, self.spec)

    def test_scientific_pass_rejects_invalid_or_over_cap_activity(self):
        for seconds in (-1, float('nan'), float('inf'), 1801):
            changed=deepcopy(self.result);changed['active_seconds']=seconds
            with self.subTest(seconds=seconds), self.assertRaisesRegex(ValueError,'activity cost'):
                operator.validate_storage_result(changed,self.spec)
        # Preserve an interrupted run's actual cleanup overrun for archival;
        # it is never promoted to a scientific pass.
        changed=deepcopy(self.result);changed.update(status='A04_INCOMPLETE',active_seconds=1801)
        operator.validate_storage_result(changed,self.spec)

    def test_fitted_archive_must_include_optimizer_and_matching_input_manifest(self):
        members = {}

        def add(name, value):
            raw = json.dumps(value, separators=(',', ':')).encode()+b'\n'
            proof = dict(name=name, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
            members[name] = proof
            return proof

        labels = dict(rows=[])
        label_pin = add('PAIR_LABELS.json', labels)
        training_input = dict(labels_sha256=label_pin['sha256'])
        input_pin = add('TRAINING_INPUT.json', training_input)
        checkpoint = dict(file='GATE_1961_CHECKPOINT_0.pt', seed=1961, updates=1000,
            binding=input_pin['sha256'], bytes=123, sha256='c'*64)
        training = dict(input=training_input, endpoints=[dict(seed=1961, checkpoint=checkpoint)])
        add('TRAINING_RESULT.json', training)
        add('GATE_1961_CHECKPOINT_0.json', checkpoint)
        members[checkpoint['file']] = dict(name=checkpoint['file'], bytes=123, sha256='c'*64)
        result = dict(pair_labels=labels, training=training)
        operator.verify_fit_archive(result, members)
        members.pop(checkpoint['file'])
        with self.assertRaisesRegex(ValueError, 'optimizer endpoint'):
            operator.verify_fit_archive(result, members)


if __name__ == '__main__':
    unittest.main()
