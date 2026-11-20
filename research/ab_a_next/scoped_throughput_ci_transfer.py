"""Verify the full scoped engineering archive independently in the publisher."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import tarfile


RUN = 'ab_a_next_a2_scoped_throughput_20261116_001'
REF = 'lotus30/doastra-ab-a-a2-scoped-throughput-20261116-001'
RUN_REFS = {RUN[:-1]+str(n): REF[:-1]+str(n) for n in (1,2,3,4)}
PROFILE_SHA = '229a853561dd8489bcfecaf03d64beaefbe3c971193a429f9b329d8291accea3'
REQUIRED = {'INPUTS.json', 'COMPUTE.json', 'MANIFEST.json', 'scoped_throughput_cloud.py', 'SOURCES.xz',
            'PROCESS.tar.gz', 'PROCESS_MANIFEST.json', 'THROUGHPUT_RESULT.json'}


def verify_process(stream, expected, base):
    indexed = {item['name']: item for item in expected}
    base.require(len(indexed) == len(expected) <= 96 and sum(row['bytes'] for row in expected) <= 64*1024**2,
                 'throughput_process_inventory_bound')
    seen = set()
    with tarfile.open(fileobj=stream, mode='r|gz') as process:
        for item in process:
            name = item.name
            path = PurePosixPath(name)
            base.require(name in indexed and name not in seen and not path.is_absolute() and '..' not in path.parts
                         and '\\' not in name and item.isfile() and 0 <= item.size == indexed[name]['bytes'],
                         'throughput_process_member_identity')
            with process.extractfile(item) as body:
                digest = hashlib.file_digest(body, 'sha256').hexdigest()
            base.require(digest == indexed[name]['sha256'], 'throughput_process_member_sha')
            seen.add(name)
    base.require(seen == indexed.keys(), 'throughput_process_member_missing')


def verify_payload(path, spec, base):
    base.verify_members(path, spec['archive'])
    files = {item['name']: item for item in spec['archive']['files']}
    with tarfile.open(path, 'r:gz') as archive:
        def read(name):
            with archive.extractfile(name) as stream:
                return json.load(stream)

        manifest = read('MANIFEST.json')['files']
        base.require(len(manifest)+1 == len(files) and {row['name']: row for row in manifest} == {
            name: row for name, row in files.items() if name != 'MANIFEST.json'}, 'throughput_outer_manifest')
        inputs, compute, result = (read(name) for name in ('INPUTS.json', 'COMPUTE.json', 'THROUGHPUT_RESULT.json'))
        base.require(inputs['run_id'] == compute['run_id'] == result['run_id'] == spec['run_id']
                     and result['binding'] == inputs['binding']
                     and compute['pins_sha256'] == files['INPUTS.json']['sha256']
                     and compute['source_sha256'] == files['scoped_throughput_cloud.py']['sha256']
                     and inputs['source_bundle'] == files['SOURCES.xz']
                     and all(row['formal_A2_execution_enabled'] is False and row['automatic_replay'] is False
                             for row in (inputs, compute, result)) and compute['new_Y_labels'] == 0,
                     'throughput_input_identity')
        budget = result['budget']
        base.require(budget == compute['budget'] and all(type(value) is int and 0 <= value <= inputs['limits'][key]
                      for key, value in budget['counts'].items()), 'throughput_budget_counts')
        if compute['status'] == 'GPU_ENGINEERING_COMPUTED_DURABLE_UPLOAD_PENDING':
            base.require(result['status'] == 'FULL_TASK_TIMING_COMPUTED' and not budget['pending']
                         and [row['head'] for row in result['heads']] == inputs['head_order']
                         and all([branch['arm'] for branch in row['branches']] == inputs['arm_order']
                                 for row in result['heads']), 'throughput_required_cells')
        else:
            base.require(compute['status'] == 'PARTIAL_OR_FAILED_DURABLE_UPLOAD_PENDING'
                         and result['status'] == 'PARTIAL_TASK_TIMING_COMPUTED', 'throughput_partial_status')
        process = read('PROCESS_MANIFEST.json')
        base.require(process['process_archive'] == result['process_archive'] == files['PROCESS.tar.gz'],
                     'throughput_process_archive_identity')
        with archive.extractfile('PROCESS.tar.gz') as stream:
            verify_process(stream, process['files'], base)


def profile(run_id=RUN):
    path = Path(__file__).with_name('ab_a_profile_base.py')
    if not path.exists():
        path = Path(__file__).with_name('a1_ci_transfer.py')
    if hashlib.sha256(path.read_bytes()).hexdigest() != PROFILE_SHA:
        raise ValueError('Exact cloud-publisher base required')
    definition = importlib.util.spec_from_file_location('scoped_throughput_cloud_profile', path)
    module = importlib.util.module_from_spec(definition)
    definition.loader.exec_module(module)
    module.RUN_ID, module.REF = run_id, RUN_REFS[run_id]
    module.REQUIRED, module.OPTIONAL = REQUIRED, set()
    module.MAX_ARCHIVE_BYTES = 72*1024**2
    module.MAX_MEMBER_BYTES = 68*1024**2
    module.verify_payload = verify_payload
    return module


def load_base(path=None):
    return profile().load_base(path)


def parse_spec(raw, base):
    return profile(json.loads(raw)['run_id']).parse_spec(raw, base)


if __name__ == '__main__':
    raise SystemExit(profile(json.loads(os.environ['AB_A_TRANSFER_SPEC'])['run_id']).main())
