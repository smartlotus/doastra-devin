"""Build a reusable exact ACT successor and execute its actual notebook CPU fixture."""
import argparse
import ast
from contextlib import contextmanager
import copy
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import uuid

from common import (
    BASE029, BASE033, CONTRACT, HERE, HISTORY_NAME, INHERITED, LEGACY_COUNT,
    OUTPUTS, QUALIFICATION, RECOVERY, RELAY_INTERVAL, ROOT, SCRATCH,
    UNKNOWN, acceptance_chain, acceptance_path, case, eligible, prepared, proof,
    put, read, reference, require_running_allowed, policy_for_revision,
)

FLAT_START = 35
MANIFEST = 'FLAT_FRONTIER.json'
CPU_PASS = 'ACT_ACTUAL_NOTEBOOK_EXACT_FLAT_FRONTIER_CPU_PASS'
DRIVE_EXPORT_SOURCE = ROOT / 'research/act_cloud_first/drive_export.py'
ROUTES = dict(scope='FORMAL_SCOPE.json', worker_terminal='formal_work/WORKER_TERMINAL.json',
              terminal_archive='FORMAL_TERMINAL.tar')
NAMES = dict(scope='scope.json', worker_terminal='worker.json', terminal_archive='terminal.tar.bin')


def bindings(revision):
    records = acceptance_chain(revision - 1)
    _, head = records[-1]
    partition = head['formal_partition_after']
    consumed = partition['accepted'] - INHERITED
    maximum = policy_for_revision(revision)['max_batch']
    selected = eligible()[consumed:consumed + maximum]
    assert selected and len(selected) == min(maximum, partition['known_unexecuted'])
    nodes, anchor = [], None
    for rev, record in records:
        folder = Path(record['source_output_root'])
        prefix = f'history/{rev:03}/'
        node = dict(revision=f'{rev:03}',
                    acceptance=dict(path=prefix + 'acceptance.json', **proof(acceptance_path(rev))))
        for key, name in ROUTES.items():
            node[key] = dict(path=prefix + NAMES[key], **record['raw_files'][f'{folder.name}/{name}'])
        if HISTORY_NAME in record['raw_files']:
            expected = read(prepared(rev) / 'FREEZE.json')
            assert expected['publish_relay'] and expected['node_count'] == len(nodes)
            assert record['history_relay'] == dict(nodes=len(nodes), proof=record['raw_files'][HISTORY_NAME])
            anchor = dict(revision=rev, nodes=len(nodes), proof=record['raw_files'][HISTORY_NAME])
        nodes.append(node)
    recent = [rev for rev, _ in records[anchor['nodes'] if anchor else 0:]]
    assert 1 <= len(recent) <= RELAY_INTERVAL
    if anchor:
        assert recent[0] == anchor['revision']
    return records, nodes, anchor, recent, partition, selected


def notebook_template():
    notebook = read(BASE033 / 'kernel/notebook.ipynb')
    lines = ''.join(notebook['cells'][0]['source']).splitlines(True)
    invocation = lines.pop()
    assert invocation.startswith('subprocess.run(')
    code = ''.join(lines)
    assert code.count('\nfor name in parent_paths:') == 1
    # Preserve the full byte gate on the exact baseline and all 88 original files.
    return notebook, code[:code.index('\nfor name in parent_paths:')], invocation


def make(revision, *, trial_package=None, deferred_drive=False):
    assert revision >= FLAT_START or trial_package is not None
    require_running_allowed(revision)
    records, nodes, anchor, recent, partition, selected = bindings(revision)
    if deferred_drive:
        assert trial_package is None and revision >= 56
        assert records[-1][1]['cloud_storage']['archive']['provider_readback'] == 'FULL_BYTE_SHA256_PASS'
    package = trial_package or prepared(revision)
    if trial_package is not None:
        assert package.resolve().is_relative_to(SCRATCH.resolve())
    assert not package.exists()
    parent_payload = read(BASE033 / 'delta_input/PAYLOAD.json')
    payload = copy.deepcopy(parent_payload)
    nonce = str(uuid.uuid4())
    old = payload['notebook_uuid']
    for key in ('root', 'home', 'input', 'output'):
        payload[key] = payload[key].replace(old.replace('-', ''), nonce.replace('-', ''))
    payload['notebook_uuid'] = nonce
    policy = policy_for_revision(revision)
    payload['scope'].update(provider_seconds=policy['provider_seconds'], max_formal_episodes=policy['max_batch'])
    payload['formal_admission'].update(status=policy['status'], provider_seconds=policy['provider_seconds'])
    if revision >= 46:
        payload['formal_admission'].update(engineering_revision=revision, whole_case_wall_seconds=400)
    payload['config']['worker_base'] = payload['root']
    payload['native_delta_ref'] = 'KERNEL_OUTPUT:' + reference(revision - 1) + '/1'
    inputs = package / 'delta_input'
    inputs.mkdir(parents=True, exist_ok=False)
    for name, expected in parent_payload['runtime_sources'].items():
        source = BASE033 / 'delta_input' / name
        assert proof(source) == expected, source
        if name in ('frontier_native026.py', 'batch.py', 'entry.py'):
            source = HERE / 'runtime' / name
        shutil.copyfile(source, inputs / name)
    for name in ('history_pack.py', 'assemble_history.py', 'session_policy.py', 'trace_summary.py', 'native_evidence.py',
                 'preflight_evidence.py'):
        shutil.copyfile(HERE / 'runtime' / name, inputs / name)
    if not deferred_drive:
        shutil.copyfile(DRIVE_EXPORT_SOURCE, inputs / 'drive_export.py')
    payload['runtime_sources'] = {p.name: proof(p) for p in inputs.iterdir()}

    legacy = RECOVERY.parent / 'recovery025/frontier_candidate002'
    manifest = dict(schema='ACT_NATIVE_FLAT_FRONTIER_V1',
                    source_packet_sha256=payload['source_packet']['sha256'],
                    original_contract_sha256=CONTRACT, original_unknown_replayed=False,
                    legacy=dict(root='legacy025',
                                frontier=dict(path='FRONTIER.json', **proof(legacy / 'FRONTIER.json')),
                                acceptance=dict(path='ROOT_ACCEPTANCE.json', **proof(legacy / 'ROOT_ACCEPTANCE.json'))),
                    nodes=nodes, acceptance=nodes[-1]['acceptance'],
                    qualification_queries_before_next_deployment=records[-1][1]['known_qualification_queries_after'])
    put(inputs / MANIFEST, manifest)
    payload['frontier'] = dict(path=MANIFEST, **proof(inputs / MANIFEST))
    payload['frontier_acceptance'] = manifest['acceptance']
    payload['formal_admission'].update(notebook_uuid=nonce, episodes=len(selected),
        known_qualification_query_spend=manifest['qualification_queries_before_next_deployment'],
        frontier_sha256=payload['frontier']['sha256'],
        frontier_acceptance_sha256=payload['frontier_acceptance']['sha256'])
    put(inputs / 'PAYLOAD.json', payload)

    notebook, code, invocation = notebook_template()
    assert code.count(repr(parent_payload['input'])) == 1
    code = code.replace(repr(parent_payload['input']), repr(payload['input']))
    embedded = {p.name: p.read_bytes() for p in inputs.iterdir()}
    for rev, node in zip(recent, nodes[-len(recent):], strict=True):
        embedded[node['acceptance']['path']] = acceptance_path(rev).read_bytes()
    publish = len(recent) == RELAY_INTERVAL or trial_package is not None
    relay_out = f'/kaggle/working/{HISTORY_NAME}' if publish else None
    code += '\nembedded=' + repr(embedded) + '\n'
    code += '''for name, value in embedded.items():
 dest = target / name
 dest.parent.mkdir(parents=True, exist_ok=True)
 dest.write_bytes(value)
sys.path.insert(0, str(target))
from assemble_history import assemble
'''
    code += f'assemble(target, Path("/kaggle/input"), parent_paths, {nodes!r}, {anchor!r}, {relay_out!r})\n'
    code += '\n_working = Path("/kaggle/working")\n'
    if deferred_drive:
        code += invocation
    else:
        code += '''
if _working.is_dir():
 from drive_export import DEFAULT_FOLDER_ID, check_destination, export_directory
 _drive_folder = os.environ.get("DOASTRA_GDRIVE_FOLDER_ID", DEFAULT_FOLDER_ID)
 try:
  check_destination(_drive_folder)
 except Exception as _error:
  raise RuntimeError(f"ACT Drive admission failed: {type(_error).__name__}") from None
'''
        code += '_worker = ' + invocation.replace('check=True', 'check=False')
        native_context = dict(partition_before=partition, selected=selected,
                          engineering_session_policy=policy,
                          qualification_before=manifest['qualification_queries_before_next_deployment'])
        code += f'''
if _working.is_dir():
 _drive_result = export_directory(_working, {revision}, _working / "ACT_DRIVE_EXPORT.json",
                                  folder_id=_drive_folder)
 if _drive_result["status"] != "DRIVE_EXPORT_FULL_BYTE_SHA_COMMITTED":
  print("ACT Drive export did not complete:", _drive_result.get("failed_stage"))
  _worker.check_returncode()
  raise RuntimeError("ACT Drive export failed before terminal completion")
 _payload = json.loads((target / "PAYLOAD.json").read_text("utf8"))
 _run_output = Path(_payload["output"])
 if (_run_output / "formal_work/WORKER_TERMINAL.json").is_file():
  sys.path.append(_payload["root"])
  from native_evidence import verify_native
  from trace_summary import summarize_committed
  from research.act_continuation_20261027.recovery351.evidence import ELIGIBLE
  _inherited = [
   _commit
   for _path in sorted((target / "history").glob("*/acceptance.json"))
   for _commit in json.loads(_path.read_bytes())["native_commits"]
  ]
  _native = verify_native(
   {revision}, _run_output, {native_context!r}, _payload,
   eligible_units=ELIGIBLE, inherited_commits=_inherited, inherited_count={INHERITED},
   contract_sha256={CONTRACT!r}, original_unknown={UNKNOWN!r}, qualification_cap={QUALIFICATION},
   policy={policy!r},
  )
  _summary = dict(schema="ACT_COMPACT_TRACE_SUMMARY_V1", revision={revision},
                  archive_sha256=_drive_result["archive"]["sha256"],
                  rows=summarize_committed(_run_output))
  (_working / "ACT_TRACE_SUMMARY.json").write_text(json.dumps(_summary), encoding="utf8")
  _evidence = dict(schema="ACT_CLOUD_NATIVE_EVIDENCE_V1", revision={revision},
                   archive_sha256=_drive_result["archive"]["sha256"],
                   completed_units=_native["completed"], native_commits=_native["commits"],
                   costs_new=_native["costs"])
  if {publish!r}:
   import tempfile
   from history_pack import unpack_pack
   with tempfile.TemporaryDirectory() as _check_root:
    unpack_pack(_working / {HISTORY_NAME!r}, Path(_check_root), {nodes!r})
   _evidence["history_relay_verified"] = True
  (_working / "ACT_NATIVE_EVIDENCE.json").write_text(json.dumps(_evidence), encoding="utf8")
_worker.check_returncode()
'''
    ast.parse(code)
    notebook['cells'][0]['source'] = code.splitlines(True)
    notebook['cells'][0]['id'] = f'act{revision:03}-exact-flat-successor'
    kernel = package / 'kernel'
    kernel.mkdir()
    put(kernel / 'notebook.ipynb', notebook)
    metadata = read(BASE033 / 'kernel/kernel-metadata.json')
    ref = reference(revision)
    metadata.update(id=ref, title=ref.split('/')[1], kernel_sources=[reference(r) + '/1' for r in recent])
    put(kernel / 'kernel-metadata.json', metadata)
    put(package / 'FREEZE.json', dict(status='ACT_EXACT_FLAT_SUCCESSOR_FROZEN',
        revision=revision, ref=ref, local_trial=trial_package is not None,
        original_contract_sha256=CONTRACT,
        original_per_unit_scientific_budget_unchanged=True,
        original_per_unit_scientific_cap=dict(controls=1000, physics_steps=50000, neural_queries=167),
        engineering_session_policy=policy,
        **({'original_budget_unchanged': True} if revision <= 45 else {'engineering_session_budget_changed': True}),
        partition_before=partition, selected=selected, qualification_before=manifest['qualification_queries_before_next_deployment'],
        qualification_new_cap=QUALIFICATION, node_count=len(nodes), recent=recent, anchor=anchor,
        publish_relay=publish, notebook=proof(kernel / 'notebook.ipynb'),
        metadata=proof(kernel / 'kernel-metadata.json'), payload=proof(inputs / 'PAYLOAD.json'),
        manifest=proof(inputs / MANIFEST), runtime_sources=payload['runtime_sources'],
        input_receipts={str(r): proof(acceptance_path(r)) for r, _ in records},
        host_sources={name: proof(HERE / name) for name in ('common.py', 'prepare.py', 'accept.py', 'provider.py', 'runtime/session_policy.py')},
        **({'drive_export_mode': 'separate_cloud_publisher'} if deferred_drive else {}),
        provider_mutations=0, observed_epoch=time.time()))


def check(revision, require_cpu=True, *, trial_package=None):
    package = trial_package or prepared(revision)
    inputs = package / 'delta_input'
    frozen = read(package / 'FREEZE.json')
    metadata = read(package / 'kernel/kernel-metadata.json')
    _, nodes, anchor, recent, partition, selected = bindings(revision)
    assert frozen['revision'] == revision and frozen['ref'] == reference(revision)
    assert frozen['local_trial'] is (trial_package is not None)
    assert frozen['original_contract_sha256'] == CONTRACT
    if revision >= 46:
        assert frozen['original_per_unit_scientific_budget_unchanged'] is True
        assert frozen['original_per_unit_scientific_cap'] == dict(controls=1000, physics_steps=50000, neural_queries=167)
        assert frozen['engineering_session_policy'] == policy_for_revision(revision)
        assert frozen['engineering_session_budget_changed'] is True
    else:
        assert frozen['original_budget_unchanged']
    assert (frozen['selected'], frozen['partition_before'], frozen['anchor'], frozen['recent']) == (selected, partition, anchor, recent)
    assert frozen['publish_relay'] == (len(recent) == RELAY_INTERVAL or trial_package is not None)
    assert frozen['node_count'] == len(nodes)
    assert read(inputs / MANIFEST)['nodes'] == nodes
    for key, name in (('notebook', 'kernel/notebook.ipynb'), ('metadata', 'kernel/kernel-metadata.json'),
                      ('payload', 'delta_input/PAYLOAD.json'), ('manifest', 'delta_input/' + MANIFEST)):
        assert frozen[key] == proof(package / name), name
    for name, expected in frozen['runtime_sources'].items():
        assert proof(inputs / name) == expected, name
    for name, expected in frozen['host_sources'].items():
        assert proof(HERE / name) == expected, name
    assert metadata['is_private'] and metadata['machine_shape'] == 'NvidiaTeslaT4'
    assert metadata['kernel_sources'] == [reference(r) + '/1' for r in recent]
    assert metadata['dataset_sources'] == read(BASE033 / 'kernel/kernel-metadata.json')['dataset_sources']
    if require_cpu:
        cpu = read(package / 'VERIFICATION.json')
        assert cpu['status'] == CPU_PASS and cpu['freeze'] == proof(package / 'FREEZE.json')
        assert cpu['selected'] == selected and cpu['partition_before'] == partition
        assert cpu['scientific_calls'] == cpu['provider_mutations'] == 0 and cpu['worker_intercepted']
    return frozen, metadata


@contextmanager
def scratch(revision):
    parent = SCRATCH.resolve()
    assert parent.parent == OUTPUTS.parent.resolve()
    parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f'{revision:03}-', dir=parent) as tmp:
        path = Path(tmp).resolve()
        assert path.parent == parent
        yield path


def stage(source, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if source.drive.casefold() == dest.drive.casefold():
        os.link(source, dest)
    else:
        shutil.copyfile(source, dest)


def fixture(revision, *, trial_package=None):
    frozen, _ = check(revision, require_cpu=False, trial_package=trial_package)
    package = trial_package or prepared(revision)
    payload = read(package / 'delta_input/PAYLOAD.json')
    code = ''.join(read(package / 'kernel/notebook.ipynb')['cells'][0]['source'])
    records = dict(acceptance_chain(revision - 1))
    with scratch(revision) as tmp:
        mounts, target = tmp / 'm', tmp / 'r'
        mounts.mkdir()
        for rev in frozen['recent']:
            home = Path(records[rev]['source_output_root'])
            for name in ROUTES.values():
                stage(home / name, mounts / f'{rev:03}' / name)
        if frozen['anchor']:
            rev = frozen['anchor']['revision']
            stage(Path(records[rev]['source_output_root']).parent / HISTORY_NAME, mounts / f'{rev:03}' / HISTORY_NAME)
        replacements = {
            '/kaggle/input/datasets/lotus30/doastra-act-cli-formal-20261101-input015':
                (RECOVERY.parent / 'formal_frontier002/prepared_formal015/flat_input').as_posix(),
            '/kaggle/input/datasets/lotus30/doastra-act-cli-formal-20261102-input022': (BASE029 / 'input').as_posix(),
            '/kaggle/input/datasets/' + payload['source_packet_route']['dataset_ref'].rsplit('/', 1)[0] + '/' +
                payload['source_packet_route']['filename']:
                (ROOT / '.runtime/act_continuation_20261027/recovery351/deployment003/launch002/input/RECOVERY351_PACKET.tar.bin').as_posix(),
            payload['input']: target.as_posix(),
            'Path("/kaggle/input")': f'Path({mounts.as_posix()!r})',
        }
        if frozen['publish_relay']:
            replacements[f'/kaggle/working/{HISTORY_NAME}'] = (tmp / HISTORY_NAME).as_posix()
        for old, new in replacements.items():
            assert old in code, old
            code = code.replace(old, new)

        actual_run, actual_symlink = subprocess.run, Path.symlink_to
        calls = []
        def intercept(args, **kwargs):
            calls.append(args)
            return subprocess.CompletedProcess(args, 0)
        def packet_link(path, source, *args, **kwargs):
            assert path.parent == target and path.name == 'SOURCE_PACKET.tar.bin'
            stage(Path(source), path)
        subprocess.run, Path.symlink_to = intercept, packet_link
        try:
            exec(compile(code, '<exact ACT notebook CPU fixture>', 'exec'), {})
        finally:
            subprocess.run, Path.symlink_to = actual_run, actual_symlink
        assert len(calls) == 1 and calls[0][2] == str(target / 'entry.py')

        sys.path[:0] = [str(target), str(ROOT)]
        for name in ('batch', 'native', 'frontier', 'core_native', 'paired', 'frontier_legacy025', 'frontier_native026'):
            sys.modules.pop(name, None)
        from preflight_evidence import verify_frontier

        result = verify_frontier(target, tmp, frozen, inherited_count=INHERITED,
                                 legacy_count=LEGACY_COUNT, unknown=UNKNOWN)
        relay = proof(tmp / HISTORY_NAME) if frozen['publish_relay'] else None
        sys.path.remove(str(target))
    put(package / 'VERIFICATION.json', dict(status=CPU_PASS, freeze=proof(package / 'FREEZE.json'),
        **result, qualification_before=frozen['qualification_before'],
        relay_fixture=relay, worker_intercepted=True, scientific_calls=0, provider_mutations=0,
        provider_mount_verified=False, observed_epoch=time.time()))


def trial(revision):
    with scratch(revision) as tmp:
        package = tmp / 'p'
        make(revision, trial_package=package)
        fixture(revision, trial_package=package)
        result = read(package / 'VERIFICATION.json')
        result['trial_only'] = True
        result['production_package_written'] = False
        put(HERE / f'OFFLINE_TRIAL_{revision:03}_{time.time_ns()}.json', result)
        print(__import__('json').dumps(result), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('operation', choices=('make', 'fixture', 'check', 'trial'))
    p.add_argument('revision', type=int)
    p.add_argument('--deferred-drive', action='store_true',
                   help='Save compute outputs to Kaggle for separate cloud-only Drive publication')
    args = p.parse_args()
    require_running_allowed(args.revision)
    if args.deferred_drive and args.operation != 'make':
        p.error('--deferred-drive requires make')
    if args.operation == 'make':
        make(args.revision, deferred_drive=args.deferred_drive)
    else:
        globals()[args.operation](args.revision)
    print(f'ACT{args.revision:03} {args.operation.upper()} PASS', flush=True)


if __name__ == '__main__':
    main()
