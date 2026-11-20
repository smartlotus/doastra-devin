"""Thin Root integration for B2 runtime024; no provider calls on import.

Original bootstrap, publication, admission, lifecycle and STOP remain owners.
This does not fabricate grants or turn terminal state into resource release.
"""
import argparse
import importlib.util
import json
from pathlib import Path, PurePosixPath
import os
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT/'reports/b2_kaggle_20261026/execution036'
sys.path.insert(0, str(ROOT))


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def interfaces():
    """Load unchanged legacy imports in this short-lived CLI only."""
    prior = load('b2_prepare012', HERE.parent/'continuation012/prepare.py')
    saved = sys.modules.get('prepare')
    sys.modules['prepare'] = prior
    try:
        actions = load('b2_actions011', HERE.parent/'launch011/root_actions.py')
        assembly = load('b2_actions012', HERE.parent/'continuation012/root_actions.py')
    finally:
        if saved is None:
            sys.modules.pop('prepare', None)
        else:
            sys.modules['prepare'] = saved
    prior.OUT = OUT
    assembly.actions = lambda: actions
    stop = load('b2_remote_stop024', HERE.parent/'runtime024/remote_stop.py')
    # Contract paths are Kaggle POSIX paths even while Root prepares on Windows.
    # Only host representation changes; shipped runtime024 source is unchanged.
    stop.OUTPUT = PurePosixPath('/kaggle/working/b2_hold011_once')
    return prior, actions, assembly, stop


def scoped(path):
    path = Path(path).resolve()
    path.relative_to(OUT.resolve())
    return path


def write(path, value):
    with Path(path).open('x', encoding='utf8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def prepare(base, bootstrap):
    prior, _, _, stop = interfaces()
    saved = sys.modules.get('remote_stop')
    sys.modules['remote_stop'] = stop
    try:
        runtime = load('b2_runtime024', HERE.parent/'runtime024/prepare.py')
    finally:
        if saved is None:
            sys.modules.pop('remote_stop', None)
        else:
            sys.modules['remote_stop'] = saved
    runtime.OUT = OUT
    return runtime.prepare(scoped(base), bootstrap, True)


def check(base):
    prior, actions, _, stop = interfaces()
    base = scoped(base)
    result = actions.check(base)
    op = prior.read(base/'OPERATIONAL_REVISION.json')
    intent = prior.read(base/'INTENT.json')
    if (op['operational_sha256'] != prior.sha(HERE.parent/'runtime024/remote_stop.py')
            or op['intent_sha256'] != stop.digest(intent)
            or op['stop_generation'] != stop.generation(intent, op['operational_sha256'])
            or op['attempts'] != 8 or op['provider_seconds'] != 2400
            or 'remote_stop024.py' not in result['files']):
        raise ValueError('EXACT_RUNTIME024_REQUIRED')
    return result


def adopt_stage(source, destination):
    """Recover only the exact unpublished Windows runtime024 preparation failure.

    Preserve partial original; no provider calls, IDs or science edits. All
    existing staged bytes are verified before create-exclusive hardlink staging.
    """
    prior, actions, _, stop = interfaces()
    source = Path(source).resolve(); destination = scoped(destination)
    expected = ROOT/'reports/b2_kaggle_20261026/runtime024/final001'
    if source != expected.resolve() or any((source/p).exists() for p in
            ('upload','lifecycle','OPERATIONAL_REVISION.json')):
        raise ValueError('ONLY_UNPUBLISHED_EXACT_PARTIAL_STAGE')
    value = actions.check(source)
    intent = prior.read(source/'INTENT.json')
    op_sha = prior.sha(HERE.parent/'runtime024/remote_stop.py')
    if prior.sha(source/'input/remote_stop024.py') != op_sha:
        raise ValueError('ORIGINAL_OPERATIONAL_SOURCE_CHANGED')
    generation = stop.generation(intent, op_sha)
    destination.mkdir(parents=True,exist_ok=False); (destination/'input').mkdir()
    for p in (source/'input').iterdir(): os.link(p,destination/'input'/p.name)
    for name in ('notebook.ipynb','INTENT.json','MOUNTS.json','BOOTSTRAP_BINDING.json',
                 'PUBLIC_ASSET_MAPPING.json','TRANSPORT_ALIAS.json'):
        with (destination/name).open('xb') as stream: stream.write((source/name).read_bytes())
    value['input_directory'] = str(destination/'input')
    write(destination/'STAGING.json',value)
    write(destination/'OPERATIONAL_REVISION.json',dict(revision='B2_RUNTIME024_REMOTE_COOPERATIVE_STOP',
        original_prepare_sha256=prior.sha(HERE.parent/'continuation012/prepare.py'),
        operational_sha256=op_sha,intent_sha256=stop.digest(intent),stop_generation=generation,
        original_science_manifest_sha256=intent['hold008_manifest_sha256'],attempts=8,
        provider_seconds=2400,cooperative_stop_only=True,provider_release_verified=False))
    write(destination/'HOST_RECOVERY036.json',dict(source=str(source),
        original_staging_sha256=prior.sha(source/'STAGING.json'),
        change='Windows host compares the unchanged Kaggle path as PurePosixPath',
        notebook_changed=False,staged_payload_changed=False,provider_calls=0))
    return check(destination)


def submit(api, base):
    base = scoped(base)
    check(base)
    # Conservative original clock starts BEFORE Save; never reset on failure.
    start = time.time()
    write(base/'DISPATCH_CLOCK036.json', dict(started_epoch=start,
        hard_deadline_epoch=start+2400, provider_seconds=2400, automatic_replay=False))
    return interfaces()[1].submit_once(api, base)


def publish(base, *, envelope=None, stop_request=False):
    prior, _, _, stop = interfaces()
    check(base)
    intent = prior.read(Path(base)/'INTENT.json')
    binding = prior.consume.load_frozen_builder().binding
    if not stop_request:
        frozen = prior.read(Path(base)/'DISPATCH_CLOCK036.json')
        p = prior.read(envelope)['receipts']['provider']
        if p['started_epoch'] > frozen['started_epoch'] or p['hard_deadline_epoch'] > frozen['hard_deadline_epoch']:
            raise ValueError('RECEIPT_MUST_NOT_EXTEND_CONSERVATIVE_CLOCK')
    source = ROOT/'reports/act_time_kaggle_20261026/revision007_launch/source_closure001/drive_transport.py'
    if prior.sha(source) != binding.TRANSPORT_SHA:
        raise ValueError('ORIGINAL_TRANSPORT_CHANGED')
    if sys.platform == 'win32':
        from research.act_time_kaggle_20261026.revision005.windows_store_bridge import windows_transport
        transport = windows_transport()
    else:
        transport = load('b2_original_transport036', source)
    store = transport.Store(transport.DriveAPI(transport.LocalAuth()))
    if stop_request:
        revision = prior.read(Path(base)/'OPERATIONAL_REVISION.json')
        return stop.publish_stop(store, intent, revision['operational_sha256'], Path(base)/'STOP_REQUEST036.json')
    return binding.publish(store, intent, envelope)


OUTPUT_CODE = r'''import contextlib,io,json,sys
from research.kaggle_adapter_20261024.account import authenticated_api
pattern=r'^(b2_hold011_once/(project/reports/b2_kaggle_20261026/hold006/native_run/.*|[A-Z_]+[.]json|logs/.*)|b2-control024-[a-f0-9]{32}/.*)$'
with contextlib.redirect_stdout(io.StringIO()):
 files,token=authenticated_api().kernels_output(sys.argv[1],path=sys.argv[2],quiet=True,file_pattern=pattern)
if token: raise ValueError('Output pagination incomplete')
print(json.dumps({'status':'RETRIEVED_NOT_ACCEPTED','files':files}))
'''


def observe(base, interpreter, cwd, *, provider=None, clock=time.time, sleep=time.sleep):
    """Finite read-only owner; reuses Can027 exact-version bounded queries.

    No Can contract/mailbox is imported into B2. Output excludes installed
    runtime/wheels and secrets. Read failure/expiry preserves UNKNOWN, no replay.
    """
    prior, _, _, _ = interfaces()
    check(base)
    base = scoped(base)
    submission = prior.read(base/'lifecycle/SUBMISSION.json')
    dispatch = prior.read(base/'DISPATCH_CLOCK036.json')
    if (dispatch['provider_seconds'] != 2400 or
            dispatch['hard_deadline_epoch'] != dispatch['started_epoch']+2400):
        raise ValueError('ORIGINAL_CLOCK_REQUIRED')
    owner = load('can_read_only027', ROOT/'research/can_kaggle_20261026/owner027/adapter.py')
    class B2Provider(owner.KaggleReadOnly):
        def outputs(self, binding, destination, deadline):
            exact = binding['submission_id']+'/'+binding['submission_version']
            return self.operation(OUTPUT_CODE, [exact, self.provider_path(destination)], deadline)
    provider = provider or B2Provider(interpreter=interpreter, cwd=cwd)
    binding = dict(submission_id=submission['ref'], submission_version=str(submission['version']))
    destination = base/'observation036'
    destination.mkdir(exist_ok=False)
    deadline = dispatch['hard_deadline_epoch']
    result = dict(status='UNKNOWN', resource_release_verified=False, automatic_replay=False,
        task_url=f"https://www.kaggle.com/code/{submission['ref']}/versions/{submission['version']}")
    try:
        while clock() < deadline-1:
            row, status = owner.observed_status(provider, binding, deadline)
            with (destination/'OBSERVATIONS.jsonl').open('a', encoding='utf8') as stream:
                stream.write(json.dumps(dict(observed_epoch=clock(), **row))+'\n')
            if status in owner.TERMINAL:
                write(destination/'TERMINAL.json', row)
                result['status'] = 'EXACT_VERSION_TERMINAL_OUTPUT_PENDING'
                download = provider.outputs(binding, destination/'output', deadline)
                files = {str(p.relative_to(destination/'output')): dict(bytes=p.stat().st_size, sha256=prior.sha(p))
                         for p in (destination/'output').rglob('*') if p.is_file()}
                total = sum(r['bytes'] for r in files.values())
                if total > 512*1024**2:
                    raise ValueError('ORIGINAL_OUTPUT_CAP_EXCEEDED_NOT_ACCEPTED')
                write(destination/'DOWNLOAD.json', dict(provider=download, files=files, bytes=total,
                    status='FULL_LOCAL_BYTES_HASHED_NOT_SCIENTIFIC_ACCEPTANCE'))
                result['status'] = 'TERMINAL_OUTPUT_RETRIEVED_NOT_ACCEPTED'
                break
            sleep(min(30, max(0, deadline-clock()-1)))
    except Exception as exc:
        result['error_type'] = type(exc).__name__
    write(destination/'RETURN.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare','adopt-stage','check','create-once','readback','submit-once',
        'assemble','publish-binding','stop','observe'])
    parser.add_argument('--base', required=True)
    for name in ('bootstrap','snapshot','receipts','destination','envelope','provider-python','provider-cwd','source'):
        parser.add_argument('--'+name)
    a = parser.parse_args()
    base = scoped(a.base)
    prior, actions, assembly, _ = interfaces()
    if a.command == 'prepare':
        if not a.bootstrap: parser.error('--bootstrap required')
        result = prepare(base, a.bootstrap)
    elif a.command == 'adopt-stage':
        if not a.source: parser.error('--source required')
        result = adopt_stage(a.source,base)
    elif a.command == 'check': result = check(base)
    elif a.command == 'assemble':
        if not all((a.snapshot,a.receipts,a.destination)): parser.error('snapshot, receipts, destination required')
        check(base)
        frozen = prior.read(base/'DISPATCH_CLOCK036.json')
        p = prior.read(a.receipts)['provider']
        if p['started_epoch'] > frozen['started_epoch'] or p['hard_deadline_epoch'] > frozen['hard_deadline_epoch']:
            raise ValueError('RECEIPT_MUST_NOT_EXTEND_CONSERVATIVE_CLOCK')
        result = assembly.assemble(base,a.snapshot,a.receipts,scoped(a.destination))
    elif a.command in ('publish-binding','stop'):
        if a.command == 'publish-binding' and not a.envelope: parser.error('--envelope required')
        result = publish(base,envelope=a.envelope,stop_request=a.command=='stop')
    elif a.command == 'observe':
        if not a.provider_python or not a.provider_cwd: parser.error('provider-python and provider-cwd required')
        result = observe(base,a.provider_python,a.provider_cwd)
    else:
        check(base)
        from research.kaggle_adapter_20261024.account import authenticated_api
        api = authenticated_api()
        engine = actions.engine(base)
        result = submit(api,base) if a.command == 'submit-once' else (
            engine.create_once(api) if a.command == 'create-once' else engine.input_readback(api))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
