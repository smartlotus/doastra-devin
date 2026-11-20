"""Publish one scoped candidate audit with finite native-operation evidence."""

import hashlib
import importlib.util
import json
from pathlib import Path
import tarfile


RUN = 'ab_a_next_a2_scoped_candidates_20261116_001'
REF = 'lotus30/doastra-ab-a-a2-scoped-candidates-20261116-001'
PROFILE_SHA = '229a853561dd8489bcfecaf03d64beaefbe3c971193a429f9b329d8291accea3'
REQUIRED = {'INPUTS.json', 'COMPUTE.json', 'MANIFEST.json', 'scoped_candidate_cpu.py', 'SOURCES.xz'}
OPTIONAL = {'CANDIDATE_AUDIT.json', 'PRECHECK.jsonl', 'NATIVE_RESET_AUDIT.json', 'NATIVE_RESET_PROGRESS.json',
            'NATIVE_RESET_RECORDS.xz'}


def verify_payload(path, spec, base):
    base.verify_members(path, spec['archive'])
    files = {row['name']: row for row in spec['archive']['files']}
    with tarfile.open(path, 'r:gz') as archive:
        def read(name):
            with archive.extractfile(name) as stream:
                return json.load(stream)

        expected = {name: proof for name, proof in files.items() if name != 'MANIFEST.json'}
        members = read('MANIFEST.json')['files']
        base.require(len(members) == len(expected) and {m['name']: m for m in members} == expected,
                     'candidate_internal_manifest_mismatch')
        compute, inputs = read('COMPUTE.json'), read('INPUTS.json')
        attempts, completed = compute['native_calls'], compute['native_api_completed']
        base.require(compute['run_id'] == inputs['run_id'] == RUN and compute['automatic_replay'] is False
                     and compute['pins_sha256'] == files['INPUTS.json']['sha256']
                     and compute['source_sha256'] == files['scoped_candidate_cpu.py']['sha256']
                     and inputs['source_bundle'] == files['SOURCES.xz'], 'candidate_input_identity_mismatch')
        base.require(inputs['native_api_calls_cap'] == 662 and type(attempts) is type(completed) is int
                     and 0 <= completed <= attempts <= 662 and all(compute[k] == 0 for k in
                     ('model_loads', 'policy_queries', 'optimizer_updates', 'new_Y_labels', 'physics_steps', 'renders')),
                     'candidate_compute_budget_mismatch')
        if 'NATIVE_RESET_PROGRESS.json' in files:
            progress = read('NATIVE_RESET_PROGRESS.json')
            base.require(progress['native_calls'] == attempts and progress['native_api_completed'] == completed,
                         'candidate_native_ledger_mismatch')
        else:
            base.require(attempts == completed == 0, 'candidate_missing_native_ledger')
        base.require(compute['status'] in {'CPU_COMPUTED_DURABLE_UPLOAD_PENDING', 'PARTIAL_OR_FAILED_DURABLE_UPLOAD_PENDING'},
                     'candidate_compute_status_mismatch')
        if compute['status'] == 'CPU_COMPUTED_DURABLE_UPLOAD_PENDING':
            result = read('CANDIDATE_AUDIT.json')
            base.require(OPTIONAL <= files.keys() and attempts == completed == 662 and compute['error'] is None
                         and result['status'] == 'SCOPED_ACTUAL_CANDIDATE_PRECHECK_COMPLETE'
                         and result['candidate_rows'] == sum(result['outcome_free_counts'].values()) == 320
                         and result['native_evidence'] == files['NATIVE_RESET_RECORDS.xz']
                         and result['precheck_evidence'] == files['PRECHECK.jsonl']
                         and result['admitted'] is False and result['formal_roots_selected'] is False,
                         'candidate_result_not_complete')


def profile():
    path = Path(__file__).with_name('ab_a_profile_base.py')
    if not path.exists():
        path = Path(__file__).with_name('a1_ci_transfer.py')
    if hashlib.sha256(path.read_bytes()).hexdigest() != PROFILE_SHA:
        raise ValueError('Exact CPU transfer profile required')
    definition = importlib.util.spec_from_file_location('scoped_catalog_cloud_profile', path)
    module = importlib.util.module_from_spec(definition)
    definition.loader.exec_module(module)
    module.RUN_ID, module.REF = RUN, REF
    module.REQUIRED, module.OPTIONAL = REQUIRED, OPTIONAL
    module.verify_payload = verify_payload
    return module


def load_base(path=None):
    return profile().load_base(path)


def parse_spec(raw, base):
    return profile().parse_spec(raw, base)


if __name__ == '__main__':
    raise SystemExit(profile().main())
