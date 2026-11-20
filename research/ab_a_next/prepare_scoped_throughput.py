"""Freeze the exact T4 engineering notebook from accepted runtime inputs."""

import argparse
import ast
import base64
import hashlib
import json
import lzma

import operate_cloud_audit as audit
from prepare_capture_projection_cpu import PLANS, SCOPE, pin, original_folder
from scoped_throughput_cloud import (ACTIVE_SECONDS, BRANCH_LIMITS, EVIDENCE_CAP, FINALIZATION_SECONDS, LEASE_SECONDS, LIMITS,
                                     REF, RUN, binding, validate)


RUNTIME = PLANS/'native_live_004'
DRAFT = PLANS/'A2_SCOPED_THROUGHPUT_DRAFT_001.json'


def original_modules(runtime):
    found = []
    for cell in audit.read(RUNTIME/'notebook.ipynb')['cells']:
        if cell['cell_type'] != 'code':
            continue
        for node in ast.walk(ast.parse(''.join(cell['source']))):
            if isinstance(node, ast.Assign) and any(getattr(t, 'id', None) == 'bundle' for t in node.targets):
                found.append(base64.b64decode(ast.literal_eval(node.value.args[0]), validate=True))
    if len(found) != 1 or audit.sha(found[0]) != runtime['source_bundle']['sha256']:
        raise ValueError('Exact accepted v15 source bundle required')
    modules = {name: base64.b64decode(body, validate=True) for name, body in json.loads(lzma.decompress(found[0])).items()}
    if {name: audit.sha(body) for name, body in modules.items()} != runtime['modules']:
        raise ValueError('Accepted source member identity differs')
    return modules


def prepare(revision=1):
    audit.guard()
    run_id, ref = RUN[:-1]+str(revision), REF[:-1]+str(revision)
    folder = PLANS/f'scoped_throughput_{revision:03d}'
    if folder.exists():
        raise FileExistsError('Reconcile this exact prepared engineering scope')
    prior_failure = None
    if revision in (2,3):
        terminal = audit.TASK/f'reports/ab_a_next/scoped_throughput_cloud_{revision-1:03d}'
        failure = audit.read(terminal/'THROUGHPUT_RESULT.json')
        durable = audit.read(terminal/'ACCEPTANCE.json')
        expected = {2: 'Expected one hash-bound NATIVE_MANIFEST.json; found 2',
                    3: 'Expected one hash-bound doastra_ab_a_a02_fte_parity_20261110_001_3c626f48770dbba3.tar.gz; found 0'}
        if (failure['run_id'] != RUN[:-1]+str(revision-1) or failure['worker'] is not None or failure['budget']['counts']
                or failure['failure']['stage'] != 'setup'
                or failure['failure']['message'] != expected[revision]
                or durable['receipt']['status'] != 'FULL_BYTE_SHA256_PASS'):
            raise ValueError('Reconcile the exact setup-only terminal archive first')
        prior_failure = dict(compute=durable['receipt']['compute'], uploaded=durable['receipt']['uploaded'],
                             worker_started=False, zero_charges=True)
    draft = audit.read(DRAFT)
    branch_draft = PLANS/'A2_SCOPED_BRANCH_TIMING_DRAFT_001.json'
    if revision == 4:
        branch = audit.read(branch_draft)
        prior = audit.read(audit.TASK/'reports/ab_a_next/scoped_throughput_cloud_003/VERIFICATION.json')
        if (prior['status'] != 'ENGINEERING_PARENT_TIMING_AND_DURABILITY_PASS_BRANCHES_UNAVAILABLE'
                or branch['prior_parent_probe']['compute'] != prior['compute']
                or branch['prior_parent_probe']['durable'] != prior['durable']
                or branch['cut_control'] != 1 or branch['excluded_formal_candidate_orders'] != [318,319]):
            raise ValueError('Accepted closed parent timing and independent branch scope required')
        draft.update(engineering_root=branch['engineering_root'])
    accepted = audit.read(audit.TASK/'reports/ab_a_next/scoped_candidate_cloud_001/VERIFICATION.json')
    if (accepted['status'] != 'SCOPED_NATIVE_CANDIDATE_PRECHECK_AND_DURABILITY_PASS'
            or draft['source']['compute'] != accepted['compute'] or draft['source']['archive'] != accepted['archive']
            or draft['source']['precheck'] != accepted['reported']['precheck_evidence']
            or draft['exclude_engineering_root_from_scientific_root_pool'] is not True
            or draft['late_primary_stratum'] != dict(epoch=120, old_age=1, cut_control=121)):
        raise ValueError('Scope-bound screened engineering root required')
    raw_precheck = (audit.TASK/'reports/ab_a_next/scoped_candidate_cloud_001/PRECHECK.jsonl').read_bytes()
    if audit.sha(raw_precheck) != draft['source']['precheck']['sha256']:
        raise ValueError('Host compact candidate identity differs')
    root = draft['engineering_root']
    last = json.loads(raw_precheck.splitlines()[root['order']])
    if not all(last[key] == value for key, value in root.items()):
        raise ValueError('Reserved engineering slot differs from the exact precheck')
    runtime = audit.read(RUNTIME/'SPEC.json')
    prior = audit.read(RUNTIME/'PREPARED.json')
    modules = original_modules(runtime)
    task_sources = audit.TASK/'research/ab_a_next'
    code_pins = [pin(task_sources/name) for name in ('scoped_throughput_cloud.py','scoped_throughput_worker.py')]
    if revision > 1:
        code_pins.append(pin(task_sources/'scoped_throughput_inputs.py'))
    for code in code_pins:
        path = audit.TASK/code['path']
        modules[path.name] = path.read_bytes()
    bundle = lzma.compress(json.dumps({name: base64.b64encode(body).decode() for name,body in sorted(modules.items())},
                                     separators=(',', ':')).encode())
    spec = {key: runtime[key] for key in ('runtime','input_archive','heads_manifest','processor_pins','head_pins',
                                          'render_settings','device','render_vendor','action_bounds_m')}
    if revision >= 3:
        spec['input_source_contexts'] = runtime['input_source_contexts']
    seeds = {str(head): int.from_bytes(hashlib.sha256(f'{RUN}/policy/{head}'.encode()).digest()[:4],'big')
             for head in draft['head_order']}
    spec.update(run_id=run_id, mode='SCOPED_A2_THROUGHPUT_ENGINEERING', scope_id=draft['scope_id'],
        engineering_root=root, head_order=draft['head_order'], arm_order=draft['arm_order'], policy_seeds=seeds,
        candidate_archive=draft['source']['archive'], candidate_precheck=draft['source']['precheck'],
        active_seconds=ACTIVE_SECONDS, finalization_seconds=FINALIZATION_SECONDS, evidence_cap_bytes=EVIDENCE_CAP,
        min_free_bytes=12*1024**3, limits=BRANCH_LIMITS if revision==4 else LIMITS,
        cut_control=1 if revision==4 else 121, source_bundle=dict(name='SOURCES.xz', bytes=len(bundle), sha256=audit.sha(bundle)),
        modules={name: audit.sha(body) for name,body in modules.items()}, formal_A2_execution_enabled=False,
        engineering_root_excluded_from_formal_pool=True, automatic_replay=False)
    if prior_failure is not None:
        spec['setup_only_predecessor'] = prior_failure
    spec['binding'] = binding(spec)
    validate(spec)
    raw = json.dumps(spec, separators=(',', ':')).encode()
    code = '''from pathlib import Path, PurePosixPath
import base64, hashlib, json, lzma, sys

root = Path('/kaggle/working')
assert Path.cwd().resolve() == root
sys.dont_write_bytecode = True
raw = base64.b64decode({spec!r}, validate=True)
assert hashlib.sha256(raw).hexdigest() == {spec_sha!r}
spec = json.loads(raw)
work = root/spec['run_id']
work.mkdir(exist_ok=False)
source = work/'source'
source.mkdir()
(work/'INPUTS.json').write_bytes(raw)
packed = base64.b64decode({bundle!r}, validate=True)
assert len(packed) == spec['source_bundle']['bytes'] and hashlib.sha256(packed).hexdigest() == spec['source_bundle']['sha256']
(work/'SOURCES.xz').write_bytes(packed)
modules = json.loads(lzma.decompress(packed))
assert modules.keys() == spec['modules'].keys()
for name, value in modules.items():
    relative = PurePosixPath(name)
    assert not relative.is_absolute() and '..' not in relative.parts and '\\\\' not in name
    file = source.joinpath(*relative.parts)
    file.parent.mkdir(parents=True, exist_ok=True)
    body = base64.b64decode(value, validate=True)
    assert hashlib.sha256(body).hexdigest() == spec['modules'][name]
    file.write_bytes(body)
(work/'scoped_throughput_cloud.py').write_bytes((source/'scoped_throughput_cloud.py').read_bytes())
sys.path.insert(0,str(source))
from scoped_throughput_cloud import cloud_job
result = cloud_job(spec,work,source)
print('SCOPED_GPU_TIMING',result['status'])
'''.format(spec=base64.b64encode(raw).decode(), spec_sha=audit.sha(raw), bundle=base64.b64encode(bundle).decode())
    compile(code, 'scoped_throughput_notebook', 'exec')
    notebook = dict(nbformat=4, nbformat_minor=5,
        metadata=dict(kernelspec=dict(name='python3', display_name='Python 3', language='python')),
        cells=[dict(cell_type='code', id='scoped-throughput', metadata={}, execution_count=None,
                    outputs=[], source=code.splitlines(keepends=True))])
    body = (json.dumps(notebook, separators=(',', ':'))+'\n').encode()
    worker = pin(task_sources/'scoped_throughput_ci_transfer.py')
    profile = pin(task_sources/'a1_ci_transfer.py')
    candidate = draft['source']['compute']
    candidate_source = f"{candidate['ref']}/{candidate['version']}"
    sources = [candidate_source]
    value = dict(schema='ab-a-next-scoped-throughput-gpu-proposal-v1', run_id=run_id, ref=ref,
        status='BOUNDED_ENGINEERING_NOT_SUBMITTED', execution_enabled=False, is_private=True, enable_gpu=True,
        enable_tpu=False, enable_internet=False, machine_shape='NvidiaTeslaT4', session_timeout_seconds=LEASE_SECONDS,
        dataset_sources=prior['dataset_sources'], kernel_sources=sources,
        parser=code_pins[0], code_pins=[*code_pins, worker, pin(SCOPE), pin(DRAFT), *([pin(branch_draft)] if revision==4 else [])],
        inputs=dict(pins_sha256=audit.sha(raw)), notebook=dict(bytes=len(body), sha256=audit.sha(body)),
        compact_result_names=['THROUGHPUT_RESULT.json'], transfer_worker=worker['path'],
        transfer_support_files=[dict(profile, cloud_name='ab_a_profile_base.py')],
        durable_destination=dict(provider='Google Drive', folder_id=original_folder(), full_byte_readback_required=True),
        host_download_bytes_cap=128*1024, active_seconds_cap=ACTIVE_SECONDS, authority='USER_A_LINE_AUTONOMOUS_CLOUD_AUTHORIZATION_20261112',
        engineering_only=True, formal_A2_execution_enabled=False, automatic_replay=False)
    if revision >= 3:
        parity_source = prior['kernel_sources'][0]
        sources.append(parity_source)
        value['kernel_source_outputs'] = {candidate_source: draft['source']['archive']['name'],
                                          parity_source: spec['input_archive']['name']}
    folder.mkdir()
    (folder/'INPUTS.json').write_bytes(raw)
    (folder/'notebook.ipynb').write_bytes(body)
    audit.write(folder/'PROPOSAL.json', value)
    return dict(status=value['status'], ref=ref, module_count=len(modules), notebook_bytes=len(body), seconds=LEASE_SECONDS)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--revision', type=int, choices=(1, 2, 3, 4), default=1)
    print(json.dumps(prepare(parser.parse_args().revision)))
