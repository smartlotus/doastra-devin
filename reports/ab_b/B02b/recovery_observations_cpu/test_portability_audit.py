"""Verify that a rehashed comparison log cannot substitute original state proofs."""
import io
import json
import math
import tarfile
import unittest

from test_audit_arrays import a, pack_tar


class PortabilityAuditTests(unittest.TestCase):
    def check(self, corrupt=False):
        spec = dict(contract_id='fixture',
                    portability=dict(dxy_abs_m=1e-12, yaw_abs_deg=1e-10, max_comparisons=2144))
        ids, coverage, source, rows = [], [], {}, []
        dxy = .042932528324920206
        actual = math.nextafter(dxy, 0.)
        for root, _, cut, _, end, *_ in a.ROOTS:
            ids.append(root)
            coverage.append(dict(root_id=root, expected_resets=1, expected_controls=end-cut,
                compared_resets=1, compared_controls=end-cut, accepted_resets=1, accepted_controls=end-cut,
                comparison_complete=True, root_committed=True))
            reset = dict(kind='reset', step=0, observation_sha256='a'*64, integration_sha256='b'*64,
                         physical_root_sha256='c'*64, initially_successful=False, dxy_m=dxy, yaw_deg=3.)
            controls = [dict(kind='control', step=step, observation_sha256='d'*64, integration_sha256='e'*64,
                action=[.2, .02], success=False, truncated=step == 1000, dxy_m=dxy, yaw_deg=3.)
                for step in range(cut+1, end+1)]
            source[root+'_DIAGNOSTIC_TRACE.jsonl'] = b'\n'.join(
                json.dumps(row).encode() for row in [reset, dict(kind='branch', arm='ddim25'), *controls])
            for row in [reset, *controls]:
                hashes = {k: [v, v] for k, v in row.items() if k.endswith('_sha256')}
                scalars = {k: dict(expected=row[k], actual=row[k], abs_error=0., within_tolerance=True)
                           for k in ('dxy_m', 'yaw_deg')}
                rows.append(dict(index=len(rows)+1, root_id=root, kind=row['kind'], step=row['step'],
                    hashes=hashes, primary={k: True for k in row if k not in scalars}, differences={},
                    exact_primary=True, in_sequence=True, accepted=True, scalars=scalars))
        rows[9]['scalars']['dxy_m'].update(actual=actual, abs_error=abs(dxy-actual))
        if corrupt:
            rows[9]['hashes']['integration_sha256'] = ['f'*64, 'f'*64]
        log = b''.join(json.dumps(row, separators=(',', ':')).encode()+b'\n' for row in rows)
        summary = dict(schema='ab-b-replay-portability-readout-v1', **spec, comparisons=2144,
            successful_comparisons=2144, exact_primary_comparisons=2144, status='COMPLETE', failure=None,
            sequence_complete=True, root_coverage=coverage, committed_root_ids=ids,
            comparison_log=dict(path='PORTABILITY_COMPARISONS.jsonl', **a.proof(log)),
            scalar_diagnostics=dict(dxy_m=dict(nonzero_count=1, nonfinite_pairs=0, max_abs_error=abs(dxy-actual)),
                                    yaw_deg=dict(nonzero_count=0, nonfinite_pairs=0, max_abs_error=0.)))
        recovered, _ = pack_tar({'PORTABILITY_READOUT.json': json.dumps(summary).encode(),
                                 'PORTABILITY_COMPARISONS.jsonl': log})
        original, _ = pack_tar(source)
        with tarfile.open(fileobj=io.BytesIO(original), mode='r:') as o, \
                tarfile.open(fileobj=io.BytesIO(recovered), mode='r:') as r:
            return a.audit_portability_rows(o, r, {'portability_readout': summary}, spec)

    def test_all_rows_match_with_one_ulp_scalar_residual(self):
        result = self.check()
        self.assertEqual(result['comparisons'], 2144)
        self.assertEqual(result['scalar_diagnostics']['dxy_m']['nonzero_count'], 1)

    def test_self_consistent_substitute_hash_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'recovery proof differs at b02ag-r02 243'):
            self.check(corrupt=True)


if __name__ == '__main__':
    unittest.main(verbosity=2)
