"""Strict archive profiles for the completed ACT source and pose CPU audits."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tarfile


PROFILE_SHA256 = '229a853561dd8489bcfecaf03d64beaefbe3c971193a429f9b329d8291accea3'
RUNS = {
    'ab_a_next_a2_act_source_20261114_001': dict(
        ref='lotus30/doastra-ab-a-next-a2-act-source-20261114-001', parser='act_source_cpu.py',
        sources={'act_source_cpu.py'}, results={'ACT_SOURCE_AUDIT.json'}),
    'ab_a_next_a2_historical_pose_20261114_001': dict(
        ref='lotus30/doastra-ab-a-next-a2-historical-pose-20261114-001', parser='historical_projection_cpu.py',
        sources={'historical_projection_cpu.py', 'reset_configuration_cpu.py', 'frozen_rng_cpu.py',
                 'ACT_CONTRACT.json', 'B_HOME_CONTEXT.json', 'ACT_DEPENDENCY_CONTEXT.json'},
        results={'HISTORICAL_POSE_AUDIT.json', 'HISTORICAL_POSES.json'}),
    'ab_a_next_a2_catalog_extend_20261114_001': dict(
        ref='lotus30/doastra-ab-a-next-a2-catalog-extend-20261114-001', parser='catalog_extend_cpu.py',
        sources={'catalog_extend_cpu.py', 'prospective_admission.py', 'reset_configuration_cpu.py', 'frozen_rng_cpu.py'},
        results={'ADMISSION_AUDIT.json', 'ADMISSION_CHECKS.json', 'ADMISSION_CATALOG.xz'}),
    'ab_a_next_a2_catalog_legacy_20261114_001': dict(
        ref='lotus30/doastra-ab-a-next-a2-catalog-legacy-20261114-001', parser='catalog_legacy_cpu.py',
        sources={'catalog_legacy_cpu.py', 'prospective_admission.py', 'reset_configuration_cpu.py',
                 'frozen_rng_cpu.py', 'LEGACY_SOURCES.xz'},
        results={'ADMISSION_AUDIT.json', 'ADMISSION_CHECKS.json', 'ADMISSION_CATALOG.xz'},
        max_member_bytes=1024*1024),
    'ab_a_next_a2_legacy_scalar_20261114_001': dict(
        ref='lotus30/doastra-ab-a-next-a2-legacy-scalar-20261114-001', parser='legacy_scalar_cpu.py',
        sources={'legacy_scalar_cpu.py', 'reset_configuration_cpu.py', 'frozen_rng_cpu.py'},
        results={'SCALAR_AUDIT.json', 'SCALAR_COMPARISONS.json'}),
    'ab_a_next_a2_capture_projection_20261116_001': dict(
        ref='lotus30/doastra-ab-a-a2-capture-projection-20261116-001', parser='capture_projection_cpu.py',
        sources={'capture_projection_cpu.py'},
        results={'CAPTURE_PROJECTION_AUDIT.json', 'CONDITIONAL_CONFIGURATIONS.json'}),
}


def verify_payload(path, spec, base, parser):
    base.verify_members(path, spec['archive'])
    indexed = {row['name']: row for row in spec['archive']['files']}
    with tarfile.open(path, 'r:gz') as archive:
        def read(name):
            with archive.extractfile(name) as stream:
                return json.load(stream)

        expected = {name: row for name, row in indexed.items() if name != 'MANIFEST.json'}
        rows = read('MANIFEST.json')['files']
        base.require(len(rows) == len(expected) and len({row['name'] for row in rows}) == len(rows)
                     and all(row == expected.get(row['name']) for row in rows), 'cpu_internal_manifest_mismatch')
        compute, inputs = read('COMPUTE.json'), read('INPUTS.json')
        base.require(compute['run_id'] == inputs['run_id'] == spec['run_id']
                     and compute['automatic_replay'] is False, 'cpu_payload_identity_mismatch')
        base.require(all(type(compute.get(key)) is int and compute[key] == 0 for key in
                         ('native_calls', 'policy_queries', 'optimizer_updates', 'model_loads', 'new_Y_labels')),
                     'cpu_nonzero_scientific_work')
        base.require(compute['status'] in ('CPU_COMPUTED_DURABLE_UPLOAD_PENDING', 'PARTIAL_OR_FAILED_DURABLE_UPLOAD_PENDING')
                     and compute['pins_sha256'] == indexed['INPUTS.json']['sha256']
                     and compute['source_sha256'] == indexed[parser]['sha256'], 'cpu_payload_source_mismatch')
        if parser == 'capture_projection_cpu.py' and compute['status'] == 'CPU_COMPUTED_DURABLE_UPLOAD_PENDING':
            derived = indexed['CONDITIONAL_CONFIGURATIONS.json']
            audit = read('CAPTURE_PROJECTION_AUDIT.json')
            payload = read(derived['name'])
            base.require(audit['status'] == 'CAPTURE_RECONSTRUCTION_VETO_ROWS_EXTRACTED'
                         and audit['configuration_file'] == derived
                         and audit['source_archive_sha256'] == inputs['source']['archive']['sha256']
                         and payload['schema'] == 'ab-a-next-capture-conditional-configurations-v1'
                         and len(payload['rows']) == len(inputs['source']['ordered_rows']) == 50
                         and all(row['role'] == 'CONDITIONAL_PINNED_RECONSTRUCTION_VETO_ONLY'
                                 for row in payload['rows']), 'capture_reconstruction_inventory_mismatch')


def profile(run_id):
    settings = RUNS[run_id]
    path = Path(__file__).with_name('ab_a_profile_base.py')
    if not path.exists():
        path = Path(__file__).with_name('a1_ci_transfer.py')
    if hashlib.sha256(path.read_bytes()).hexdigest() != PROFILE_SHA256:
        raise ValueError('Verified CPU transfer profile differs')
    spec = importlib.util.spec_from_file_location('auxiliary_cpu_archive_profile', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.RUN_ID, module.REF = run_id, settings['ref']
    module.REQUIRED = {'INPUTS.json', 'COMPUTE.json', 'MANIFEST.json'} | settings['sources']
    module.OPTIONAL = settings['results']
    module.MAX_MEMBER_BYTES = settings.get('max_member_bytes', module.MAX_MEMBER_BYTES)
    module.verify_payload = lambda path, spec, base: verify_payload(path, spec, base, settings['parser'])
    return module


def load_base(path=None):
    return profile(next(iter(RUNS))).load_base(path)


def parse_spec(raw, base):
    return profile(json.loads(raw)['run_id']).parse_spec(raw, base)


def transfer(spec, opener, base):
    return profile(spec['run_id']).transfer(spec, opener, base)


def main():
    try:
        return profile(json.loads(os.environ.get('AB_A_TRANSFER_SPEC', ''))['run_id']).main()
    except Exception:
        print('AB_A_TRANSFER_FAILED invalid_input_or_transport_failure', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
