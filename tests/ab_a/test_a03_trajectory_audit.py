"""Trace analysis verifies cloud bytes and keeps the paired selection evidence."""
import gzip
import hashlib
import io
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import unittest

from research.ab_a import a03_trajectory_audit as audit


class AuditTests(unittest.TestCase):
    def test_discordant_pair_checks_all_available_arms_and_exact_archive(self):
        rows, members = [], {}
        for arm in audit.ARMS:
            status = 'SUCCESS' if arm in ('H6', 'H6_shadow') else 'VALID_POLICY_FAILURE'
            name = f'TRACE_u_{arm}.jsonl.gz'
            row = dict(root_id='root', head=6101, arm=arm, unit_id=f'u_{arm}', status=status,
                       controls=2, policy_queries=2, termination_reason='fixture', journal=name)
            steps = [dict(kind='initial', unit=dict(unit_id=row['unit_id']), root=dict(physical='bound'))]
            for control in (0, 1):
                step = dict(control=control, action=[.1, .02 if control and arm == 'H1' else 0],
                    input_sha256='same', integration_sha256=f'state{control}', truth=dict(dxy=.02, dyaw=.1),
                    decision=dict(reason='REPLACE_REQUESTED' if arm == 'H1' else 'CONTINUE_ALIGNED_OLD',
                                  contributions=[], queries=[]))
                steps.append(dict(kind='control', trace=step))
            steps.append(dict(kind='terminal', status=status, termination_reason='fixture'))
            raw = gzip.compress(''.join(json.dumps(step)+'\n' for step in steps).encode())
            row.update(output_bytes=len(raw), journal_sha256=hashlib.sha256(raw).hexdigest())
            members[name] = raw
            rows.append(row)
        result = dict(run_id='bound', contract_id='contract', episodes=rows)
        members[audit.RESULT_NAME] = json.dumps(result).encode()
        with TemporaryDirectory() as directory:
            path = Path(directory)/'archive.tar.gz'
            with tarfile.open(path, 'w:gz') as archive:
                for name, body in sorted(members.items()):
                    member = tarfile.TarInfo(name)
                    member.size = len(body)
                    archive.addfile(member, io.BytesIO(body))
            accepted = dict(result=result, automatic_replay=False,
                archive=dict(file_id='fixture', provider_readback='FULL_BYTE_SHA256_PASS',
                    bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
            report = audit.audit(path, accepted)
            pair, = report['discordant_pairs']
            first = pair['first_executed_action_divergence']
            self.assertEqual(first['control'], 1)
            self.assertTrue(first['prior_integration_equal'] and first['input_sha256_equal'])
            self.assertEqual(first['h1']['reason'], 'REPLACE_REQUESTED')
            self.assertEqual(pair['arms']['H6']['repeated_xy_transitions'], 1)
            self.assertEqual(pair['arms']['H1']['repeated_xy_transitions'], 0)
            self.assertEqual(pair['arms']['H1']['final_window_xy_range_m'], [0., .02])
            self.assertAlmostEqual(pair['arms']['H1']['rms_xy_step_m'], .02)
            self.assertEqual(first['previous_executed_xy'], [.1, 0])
            self.assertEqual(set(pair['arms']), set(audit.ARMS))
            accepted['archive']['sha256'] = 'a'*64
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                audit.audit(path, accepted)


if __name__ == '__main__':
    unittest.main()
