"""Real-byte deployment/successor audit with an explicit CPU-only staging stub.

This writes only an audit receipt, never a JOB/STAGING, and cannot start a job.
It exercises production source/deployment/successor verification against the
actual009 files while the genuine Linux VM staging remains unavailable.
"""
import argparse
import hashlib
from pathlib import Path

from .freeze import rebound_successor
from ..job_prepare004.entry_block import immutable, read, sha
from ..successor_scope010.scope import verify_successor


def audit(deployment, parent, registration, terminal, cost_evidence, output, *, manifest_sha256):
    output = Path(output)
    if output.exists():
        raise FileExistsError('Absent audit output required')
    test_binding = hashlib.sha256(b'CPU_ONLY_AUDIT_STAGING_STUB_NOT_ACTUAL_VM_STAGING').hexdigest()
    reg = read(registration)
    child, outer = rebound_successor(read(parent), reg, terminal, deployment,
        expected_manifest_sha256=manifest_sha256, staging_sha256=test_binding,
        cost_evidence_sha256=sha(cost_evidence))
    record = dict(status='REAL_BYTES_REBIND_CPU_AUDIT_PASS_NOT_VM_FREEZE', fixture_staging_only=True,
        candidate_persisted=False, job_frozen=False, vm_prepared=False, job_started=False,
        original_parent_job_id=read(parent)['job_id'], execution_deployment=child['matrix_blueprint']['execution_deployment'],
        remaining_case_keys=verify_successor(child, reg),
        deployment_model_bindings_verified=len(child['matrix_blueprint']['models']),
        inference_model_packages_reverified=False,
        full_matrix_cells=len(child['matrix_blueprint']['cases']),
        cost_evidence_sha256=sha(cost_evidence), retained_budget=child['matrix_blueprint']['budget'],
        provider_calls=0, model_queries=0, credential_read=False,
        source_closure_verified=True, real_byte_deployment_verified=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    immutable(output, record)
    return record


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('deployment', 'parent', 'registration', 'terminal', 'cost-evidence', 'output', 'manifest-sha256'):
        parser.add_argument('--' + name, required=True)
    args = parser.parse_args()
    print(audit(args.deployment, args.parent, args.registration, args.terminal,
               args.cost_evidence, args.output, manifest_sha256=args.manifest_sha256)['status'])
