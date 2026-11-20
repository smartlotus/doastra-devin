"""Run a zero-science CPU trace audit on an already accepted A03 shard."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import operate_a02_ci_publish as publisher
import operate_a02_native_runtime as runtime
from a02_cloud_native import write_json


RESULT = 'AB_A_TRAJECTORY_AUDIT.json'


def identities(index, motion=False, pair=False):
    if pair:
        return (runtime.ROOT/f'ab_a_a04_pairaudit_20261112_{index:03}',
                f'lotus30/doastra-ab-a-pair-audit-20261112-{index:03}')
    kind = 'motion' if motion else 'trajectory'
    return (runtime.ROOT/f'ab_a_a03_{kind}_20261111_{index:03}',
            f'lotus30/doastra-ab-a-{kind}-20261111-{index:03}')


def launch(api, shard, motion=False, pair=False):
    from research.b1_remaining_kaggle_20261025.batch_bridge import targeted_absence
    from research.b1_remaining_kaggle_20261025.reference_dispatch import single_save_transport
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest, KernelExecutionType

    folder, ref = identities(shard, motion, pair)
    if any(path.name != '.writer.lock' for path in folder.iterdir()):
        raise FileExistsError('Reconcile the same trace-audit run')
    selected = ((1, 2, 3) if shard == 1 else (4,)) if motion else (shard,)
    acceptances = [runtime.read(runtime.ROOT/f'ab_a_a03_mechanism_20261111_{index:03}/ci_publisher/ACCEPTANCE.json')
                   for index in selected] if not pair else [runtime.read(
                       runtime.ROOT/'ab_a_a04_pair_20261111_002/ci_publisher/ACCEPTANCE.json')]
    for accepted in acceptances:
        expected_status = 'A04_FIT_COMPLETE_PENDING_VALIDATION' if pair else 'A03_MECHANISM_SHARD_COMPUTED'
        if (accepted['status'] != expected_status
                or accepted['archive']['provider_readback'] != 'FULL_BYTE_SHA256_PASS'):
            raise ValueError('Trace auditing requires an accepted scientific archive')
    if pair:
        acceptances[0] = dict(acceptances[0],
            archive_manifest=runtime.read(runtime.ROOT/'ab_a_a04_pair_20261111_002/ci_publisher/AB_A_DRIVE_RECEIPT.json')['archive']['files'],
            audit_spec=runtime.read(runtime.ROOT/'ab_a_a04_pair_20261111_002/FREEZE.json')['spec'])
    module = 'a04_archive_audit.py' if pair else 'a03_trajectory_audit.py'
    source = Path(__file__).with_name(module).read_bytes()
    identity = dict(run_id=folder.name, source_sha256=hashlib.sha256(source).hexdigest(),
        archives=[accepted['archive'] for accepted in acceptances],
        computes=[accepted['compute'] for accepted in acceptances], automatic_replay=False, scientific_calls=0)
    cell = '\n'.join(['from pathlib import Path', 'import json,hashlib',
        f'source={source!r}', f'identity={identity!r}', f'acceptances={acceptances!r}',
        'assert hashlib.sha256(source).hexdigest() == identity["source_sha256"]',
        'namespace={"__name__":"ab_a_cloud_analysis"}',
        f'exec(compile(source,{module!r},"exec"),namespace)',
        'results=[]', 'for accepted in acceptances:',
        '    files=list(Path("/kaggle/input").rglob(accepted["archive"]["name"]))',
        '    if len(files)!=1: raise ValueError("Missing exact mounted A03 archive")',
        '    results.append(namespace["audit"](files[0],accepted))',
        ('result={"archive_results":results,"automatic_replay":False}' if motion else 'result=results[0]'),
        'result["provenance"]=identity',
        'payload=json.dumps(result,separators=(",",":"),allow_nan=False).encode()+b"\\n"',
        'if len(payload)>256*1024: raise ValueError("Compact A03 audit bound exceeded")',
        f'with Path("/kaggle/working/{RESULT}").open("xb") as output: output.write(payload)'])
    compile(cell, ref, 'exec')
    notebook = dict(nbformat=4, nbformat_minor=5, metadata={'kernelspec': dict(name='python3', language='python', display_name='Python 3')},
        cells=[dict(cell_type='code', id='trace-audit', source=cell.splitlines(True), metadata={}, execution_count=None, outputs=[])])
    write_json(folder/'notebook.ipynb', notebook)
    frozen = dict(ref=ref, identity=identity, notebook=runtime.original.proof(folder/'notebook.ipynb'),
        kernel_sources=[accepted['compute']['ref']+'/1' for accepted in acceptances], session_timeout_seconds=420,
        enable_gpu=False, enable_internet=False, result_name=RESULT)
    write_json(folder/'FREEZE.json', frozen)
    absence = targeted_absence(api, ref, {'ref': accepted['compute']['ref']})
    write_json(folder/'SAVE_ATTEMPT.json', dict(frozen=frozen, absence=absence,
        authorization='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016',
        attempted_utc=datetime.now(timezone.utc).isoformat()))
    request = ApiSaveKernelRequest()
    request.slug, request.new_title = ref, ref.split('/')[1]
    request.text = (folder/'notebook.ipynb').read_text('utf8')
    request.language, request.kernel_type, request.is_private = 'python', 'notebook', True
    request.enable_gpu, request.enable_tpu, request.enable_internet = False, False, False
    request.kernel_data_sources = frozen['kernel_sources']
    request.session_timeout_seconds = 420
    request.kernel_execution_type = KernelExecutionType.SAVE_AND_RUN_ALL
    publisher.allowed(folder)
    with api.build_kaggle_client() as client, single_save_transport(client):
        saved = client.kernels.kernels_api_client.save_kernel(request).to_dict()
    write_json(folder/'SAVE_RESPONSE.json', saved)
    return saved


def observe(api, shard, motion=False, pair=False):
    from research.b1_remaining_kaggle_20261025.provider_snapshot import sdk_read
    from kagglesdk.kernels.types.kernels_api_service import (
        ApiGetKernelRequest, ApiGetKernelSessionStatusRequest, ApiListKernelSessionOutputRequest)

    folder, ref = identities(shard, motion, pair)
    frozen, saved = (runtime.read(folder/name) for name in ('FREEZE.json', 'SAVE_RESPONSE.json'))

    def request(kind):
        value = kind()
        value.user_name, value.kernel_slug = ref.split('/')
        value.version_label = 'v1'
        return value

    actual = sdk_read(api, 'get_kernel', request(ApiGetKernelRequest))
    meta = actual.metadata
    if ((meta.id, meta.ref, meta.current_version_number) != (saved['kernelId'], ref, 1)
            or not meta.is_private or meta.enable_gpu or meta.enable_internet
            or runtime.original.code_cells(json.loads(actual.blob.source)) != runtime.original.code_cells(runtime.read(folder/'notebook.ipynb'))):
        raise ValueError('Trace-audit provider identity or source differs')
    status = sdk_read(api, 'get_kernel_session_status', request(ApiGetKernelSessionStatusRequest)).status.name
    result = dict(kernel_id=meta.id, version=1, source_sha256=hashlib.sha256(actual.blob.source.encode()).hexdigest(),
        provider_status=status, observed_utc=datetime.now(timezone.utc).isoformat())
    if status == 'COMPLETE':
        with api.build_kaggle_client() as client:
            files = client.kernels.kernels_api_client.list_kernel_session_output(request(ApiListKernelSessionOutputRequest)).files
        item, = [item for item in files if item.file_name == RESULT]
        body = runtime.original.read_compact(item.url)
        if len(body) > 256*1024:
            raise ValueError('Trace-audit compact result exceeds its bound')
        value = json.loads(body)
        if value['provenance'] != frozen['identity'] or value['automatic_replay'] is not False:
            raise ValueError('Trace-audit provenance differs')
        path = folder/RESULT
        if path.exists():
            if path.read_bytes() != body:
                raise ValueError('Trace-audit immutable result changed')
        else:
            with path.open('xb') as stream:
                stream.write(body)
        pairs = len(value['discordant_pairs']) if 'discordant_pairs' in value else sum(
            len(row['discordant_pairs']) for row in value['archive_results'])
        result.update(compact_result=dict(name=RESULT, bytes=len(body), sha256=hashlib.sha256(body).hexdigest()),
                      discordant_pairs=pairs)
        if not (folder/'READBACK.json').exists():
            write_json(folder/'READBACK.json', result)
    return result


if __name__ == '__main__':
    from research.kaggle_adapter_20261024.account import authenticated_api

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=('launch', 'observe'))
    selected = parser.add_mutually_exclusive_group(required=True)
    selected.add_argument('--shard', type=int, choices=range(1, 5))
    selected.add_argument('--motion-batch', type=int, choices=(1, 2))
    selected.add_argument('--pair-audit', type=int, choices=(1,))
    args = parser.parse_args()
    index = args.shard if args.shard is not None else (args.motion_batch if args.motion_batch is not None else args.pair_audit)
    motion = args.motion_batch is not None
    pair = args.pair_audit is not None
    folder, _ = identities(index, motion, pair)
    with publisher.writer(folder):
        result = (launch if args.operation == 'launch' else observe)(authenticated_api(), index, motion, pair)
    print(json.dumps(result))
