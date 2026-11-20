"""Synthetic integrity and scientific-semantics checks; no historical raw downloads."""
import copy
import gzip
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tarfile
import tempfile
import time
import unittest


SOURCE = Path(__file__).resolve().parents[2]/'research/ab_a_next/cloud_journal_audit.py'
spec = importlib.util.spec_from_file_location('cloud_journal_audit', SOURCE)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class ArchiveIntegrity(unittest.TestCase):
    def test_full_inventory_and_digest_reject_substitution(self):
        # A correct outer archive digest must not mask a substituted member.
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'fixture.tar.gz'
            body = b'{"synthetic":true}\n'
            with tarfile.open(path, 'w:gz') as archive:
                member = tarfile.TarInfo('SYNTHETIC.json')
                member.size = len(body)
                archive.addfile(member, io.BytesIO(body))
            entry = dict(uploaded=dict(bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest()),
                         files=[dict(name='SYNTHETIC.json', bytes=len(body), sha256=hashlib.sha256(body).hexdigest())])
            self.assertEqual(audit.read_archive(path, entry, time.monotonic()+10), {'SYNTHETIC.json': body})
            wrong = copy.deepcopy(entry)
            wrong['files'][0]['sha256'] = '0'*64
            with self.assertRaisesRegex(ValueError, 'Member SHA-256'):
                audit.read_archive(path, wrong, time.monotonic()+10)
            wrong = copy.deepcopy(entry)
            wrong['files'][0]['name'] = 'ANOTHER.json'
            with self.assertRaisesRegex(ValueError, 'Unexpected archive member'):
                audit.read_archive(path, wrong, time.monotonic()+10)
            with self.assertRaisesRegex(ValueError, 'deadline'):
                audit.read_archive(path, entry, time.monotonic()-1)

    def test_reject_unbounded_journal_record(self):
        with self.assertRaisesRegex(ValueError, 'bound'):
            audit.records(gzip.compress(b' '+b'x'*128*1024+b'\n'))

    def test_parsing_also_observes_deadline(self):
        with self.assertRaisesRegex(ValueError, 'deadline'):
            audit.records(gzip.compress(b'{"synthetic":true}\n'), time.monotonic()-1)


def branch_fixture():
    old = dict(queried_at=6, plan_id='old', actions=[[.2, 0.]]*6)
    new = dict(queried_at=8, available_at=8, source_id='fte', plan_id='next', actions=[[.21, 0.]]*6)
    def control(index, plan, lane):
        return dict(kind='control', control=index, plan_id=plan['plan_id'], lane=lane, action=plan['actions'][lane],
            truth_before=dict(control=index, time=index*.1), truth_after=dict(control=index+1, time=(index+1)*.1),
            terminated=False, truncated=False, integration_sha256='a')
    row = dict(slot=dict(control=7, source_id='fte'), cut_identity={'native': 'synthetic'}, branches=dict(
        continue_=dict(status='VALID_POLICY_FAILURE', reason='CONTROL_HORIZON', completed_controls=2,
                       full_success=False, evidence='branch.gz', evidence_sha256='synthetic')))
    row['branches']['continue'] = row['branches'].pop('continue_')
    journal = [dict(kind='restore', cut_identity=row['cut_identity'], intervention='continue'),
        control(7, old, 1), dict(kind='query', plan=new), control(8, new, 0),
        dict(kind='terminal', status='VALID_POLICY_FAILURE', reason='CONTROL_HORIZON', completed_controls=2)]
    return journal, row, dict(queue=dict(old=old))


class BranchSemantics(unittest.TestCase):
    def test_common_clock_and_lane_alignment(self):
        journal, row, meta = branch_fixture()
        steps, summary = audit.check_a04_branch(journal, row, 'continue', meta)
        self.assertEqual(len(steps), 2)
        self.assertEqual(summary['query_count'], 1)
        wrong = copy.deepcopy(journal)
        wrong[2]['plan']['queried_at'] = 7
        with self.assertRaisesRegex(ValueError, 'query binding'):
            audit.check_a04_branch(wrong, row, 'continue', meta)
        wrong = copy.deepcopy(journal)
        wrong[1]['lane'] = 0
        with self.assertRaisesRegex(ValueError, 'lane alignment'):
            audit.check_a04_branch(wrong, row, 'continue', meta)
        with self.assertRaisesRegex(ValueError, 'after terminal'):
            audit.check_a04_branch(journal+[journal[1]], row, 'continue', meta)

    def test_success_and_envelope_are_not_silently_reclassified(self):
        journal, row, meta = branch_fixture()
        wrong = copy.deepcopy(journal)
        wrong[1]['terminated'] = True
        with self.assertRaisesRegex(ValueError, 'after success'):
            audit.check_a04_branch(wrong, row, 'continue', meta)
        wrong = copy.deepcopy(journal)
        wrong[1]['action'] = [.5, 0.]
        wrong_meta = copy.deepcopy(meta)
        wrong_meta['queue']['old']['actions'][1] = [.5, 0.]
        with self.assertRaisesRegex(ValueError, 'envelope classification'):
            audit.check_a04_branch(wrong, row, 'continue', wrong_meta)

    def test_divergence_and_zero_motion_remain_distinct(self):
        motion = audit.motion([[.2, 0.]]*3)
        self.assertIsNone(motion['direction_circular_mean_deg'])
        self.assertEqual(motion['zero_increments'], 2)
        self.assertEqual(motion['late_target_range_m'], [0., 0.])
        self.assertIsNone(audit.divergence([], [])['control'])
        common = dict(action=[.2, 0.], integration_sha256='same')
        other = dict(action=[.21, 0.], integration_sha256='different')
        self.assertEqual(audit.divergence([common, common], [common, other], 7)['control'], 8)


class PopulationIdentity(unittest.TestCase):
    def test_a03_complete_invalid_population_and_exact_order(self):
        bodies, episodes = {}, []
        for root in range(6):
            for head in (6101, 6102):
                for arm in ('H6', 'H1', 'TE', 'RDE', 'PACE', 'H6_shadow'):
                    unit_id = f'SYNTHETIC_{root}_{head}_{arm}'
                    journal = [dict(kind='initial', unit=dict(unit_id=unit_id), root=dict(root_id=root, initial_success=True)),
                        dict(kind='terminal', status='INVALID_INITIAL', termination_reason='ORIGINAL_NATIVE_INITIAL_SUCCESS',
                             full_success=False, first_success_control=None)]
                    body = gzip.compress(('\n'.join(json.dumps(row) for row in journal)+'\n').encode())
                    name = unit_id+'.jsonl.gz'
                    bodies[name] = body
                    episodes.append(dict(unit_id=unit_id, root_id=f'SYNTHETIC_{root}', head=head, arm=arm,
                        controls=0, journal=name, output_bytes=len(body), journal_sha256=hashlib.sha256(body).hexdigest(),
                        status='INVALID_INITIAL', termination_reason='ORIGINAL_NATIVE_INITIAL_SUCCESS', full_success=False,
                        first_success_control=None, policy_queries=0, shadow_queries=0))
        bodies['AB_A_MECHANISM_RESULT.json'] = json.dumps(dict(run_id='SYNTHETIC', contract_id='SYNTHETIC', episodes=episodes)).encode()
        entry = dict(run_id='SYNTHETIC', contract='SYNTHETIC', expected_unit_ids=[row['unit_id'] for row in episodes])
        result = audit.audit_a03(bodies, entry)
        self.assertEqual(len(result['rows']), 72)
        self.assertEqual(result['statuses'], {'INVALID_INITIAL': 72})
        wrong = copy.deepcopy(entry)
        wrong['expected_unit_ids'].reverse()
        with self.assertRaisesRegex(ValueError, 'frozen unit order'):
            audit.audit_a03(bodies, wrong)

    def test_a04_missing_population_retains_slots_and_rejects_duplicates(self):
        rows, bodies = [], {}
        for root in range(16):
            root_id = f'SYNTHETIC_{root}'
            bodies[f'capture_{root_id}.jsonl.gz'] = gzip.compress(b'{"kind":"control","control":2,"terminated":true}\n')
            for control in (7, 65):
                slot = dict(root_id=root_id, head=6101, cut_id=f'{root_id}_{control}', control=control, order=len(rows))
                rows.append(dict(slot=slot, label=None, cut_identity=None, branches=dict(continue_={}, replace={}),
                                 missing_reasons=['CAPTURE_ORIGINAL_NATIVE_FULL_SUCCESS']))
                rows[-1]['branches']['continue'] = rows[-1]['branches'].pop('continue_')
        result = dict(run_id='SYNTHETIC', binding='SYNTHETIC', pair_labels=dict(rows=rows, feature_fields=[]))
        bodies['AB_A_PAIR_RESULT.json'] = json.dumps(result).encode()
        entry = dict(run_id='SYNTHETIC', contract='SYNTHETIC', expected_slots=[row['slot'] for row in rows])
        accepted = audit.audit_a04(bodies, entry)
        self.assertEqual(accepted['labels'], {'None': 32})
        self.assertEqual(len(accepted['rows']), 32)
        result['pair_labels']['rows'][-1] = copy.deepcopy(rows[0])
        bodies['AB_A_PAIR_RESULT.json'] = json.dumps(result).encode()
        with self.assertRaisesRegex(ValueError, 'frozen slot identity/order'):
            audit.audit_a04(bodies, entry)


if __name__ == '__main__':
    unittest.main()
