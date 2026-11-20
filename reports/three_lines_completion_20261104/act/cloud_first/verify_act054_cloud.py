"""One bounded cloud CPU validation of the existing ACT054 originals."""

import argparse
import base64
import hashlib
import json
from pathlib import Path
import sys
import zlib

HERE = Path(__file__).resolve().parent
CHAIN = HERE.parent / 'finite_chain'
sys.path.insert(0, str(CHAIN))
from common import (CONTRACT, INHERITED, QUALIFICATION, ROOT, UNKNOWN, acceptance_chain,
                    acceptance_path, eligible, policy_for_revision, prepared, proof, put, read)

REVISION = 54
REF = 'lotus30/doastra-act054-cloud-native-evidence-20261108'
RUN = ROOT / '.runtime/act_cloud_first/native_evidence_probe_054'
RECEIPT = 'ACT054_CLOUD_NATIVE_EVIDENCE_PROBE.json'
PROBE = '''
import base64, hashlib, json, signal, sys, tempfile, zlib
from pathlib import Path

signal.signal(signal.SIGALRM, lambda *_: sys.exit("ACT cloud validation deadline"))
signal.alarm(360)
config = json.loads(zlib.decompress(base64.b85decode(CONFIG)))
with tempfile.TemporaryDirectory() as workspace:
    workspace = Path(workspace)
    for name, source in config["modules"].items():
        (workspace / name).write_text(source, encoding="utf8")
    sys.path.insert(0, str(workspace))
    from native_evidence import verify_native
    from trace_summary import summarize_committed
    from assemble_history import proof

    matches = [item for item in Path("/kaggle/input").rglob("FORMAL_SCOPE.json")
               if item.is_file() and proof(item) == config["scope"]]
    assert len(matches) == 1, "Exact ACT054 scope mount is missing or ambiguous"
    home = matches[0].parent
    root = home.parent
    for name, expected in config["raw_files"].items():
        member = root / name
        assert member.resolve().is_relative_to(root.resolve()) and proof(member) == expected, name
    verdict = verify_native(54, home, config["freeze"], config["payload"], **config["arguments"])
    rows = summarize_committed(home)
    def digest(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()
    receipt = dict(status="ACT054_CLOUD_NATIVE_EVIDENCE_PASS", files=len(config["raw_files"]),
                   completed_units=verdict["completed"], costs_new=verdict["costs"],
                   native_commits_sha256=digest(verdict["commits"]), trace_rows_sha256=digest(rows),
                   scientific_calls=0, drive_writes=0)
    Path("/kaggle/working/ACT054_CLOUD_NATIVE_EVIDENCE_PROBE.json").write_text(
        json.dumps(receipt), encoding="utf8")
signal.alarm(0)
'''


def build():
    accepted = read(acceptance_path(REVISION))
    package = prepared(REVISION)
    inputs = package / 'delta_input'
    freeze = read(package / 'FREEZE.json')
    assert accepted['transport_freeze'] == proof(package / 'FREEZE.json')
    assert freeze['payload'] == proof(inputs / 'PAYLOAD.json')
    modules = {}
    for name in ('native.py', 'frontier.py', 'frontier_legacy025.py', 'frontier_native026.py',
                 'history_pack.py', 'assemble_history.py', 'session_policy.py'):
        assert proof(inputs / name) == freeze['runtime_sources'][name]
        modules[name] = (inputs / name).read_text(encoding='utf8')
    for name in ('native_evidence.py', 'trace_summary.py'):
        modules[name] = (CHAIN / 'runtime' / name).read_text(encoding='utf8')
    arguments = dict(eligible_units=eligible(), inherited_count=INHERITED, contract_sha256=CONTRACT,
                     original_unknown=UNKNOWN, qualification_cap=QUALIFICATION, policy=policy_for_revision(REVISION),
                     inherited_commits=[commit for _, old in acceptance_chain(REVISION - 1)
                                        for commit in old['native_commits']])
    config = dict(scope=accepted['scope'], raw_files=accepted['raw_files'], modules=modules,
                  freeze=freeze, payload=read(inputs / 'PAYLOAD.json'), arguments=arguments)
    code = 'CONFIG = ' + repr(base64.b85encode(zlib.compress(json.dumps(config).encode())).decode()) + '\n' + PROBE
    compile(code, REF, 'exec')
    return code, accepted


def submit(api):
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest, KernelExecutionType
    from provider import source_now
    from research.b1_remaining_kaggle_20261025.batch_bridge import targeted_absence
    from research.b1_remaining_kaggle_20261025.reference_dispatch import single_save_transport

    if RUN.exists():
        raise FileExistsError('Existing cloud verification attempt requires exact readback')
    code, accepted = build()
    source = source_now(api, REVISION)
    assert source['source_sha256'] == accepted['identity']['source_sha256']
    absence = targeted_absence(api, REF, source)
    request = ApiSaveKernelRequest()
    request.slug = REF
    request.new_title = REF.split('/')[1]
    request.text = code
    request.language = 'python'
    request.kernel_type = 'script'
    request.is_private = True
    request.enable_gpu = False
    request.enable_tpu = False
    request.enable_internet = False
    request.kernel_data_sources = [source['ref'] + '/1']
    request.session_timeout_seconds = 600
    request.kernel_execution_type = KernelExecutionType.SAVE_AND_RUN_ALL
    RUN.mkdir(parents=True)
    (RUN / 'source.py').write_text(code, encoding='utf8', newline='\n')
    put(RUN / 'SAVE_ATTEMPT.json', dict(ref=REF, source=source, absence=absence,
                                      notebook=proof(RUN / 'source.py'), scientific_calls=0))
    with api.build_kaggle_client() as client, single_save_transport(client):
        response = client.kernels.kernels_api_client.save_kernel(request).to_dict()
    put(RUN / 'SAVE_RESPONSE.json', response)
    assert response['ref'].removeprefix('/code/').lstrip('/') == REF and response['versionNumber'] == 1
    return response


def observe(api):
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest, ApiGetKernelSessionStatusRequest
    from common import case
    from research.b1_remaining_kaggle_20261025.provider_snapshot import sdk_read

    saved = read(RUN / 'SAVE_RESPONSE.json')
    source_request = ApiGetKernelRequest()
    status_request = ApiGetKernelSessionStatusRequest()
    for request in (source_request, status_request):
        request.user_name, request.kernel_slug = REF.split('/')
        request.version_label = 'v1'
    actual = sdk_read(api, 'get_kernel', source_request)
    assert actual.metadata.id == saved['kernelId'] and actual.metadata.is_private
    assert actual.blob.source.strip() == (RUN / 'source.py').read_text(encoding='utf8').strip()
    status = sdk_read(api, 'get_kernel_session_status', status_request).status.name
    if status not in ('COMPLETE', 'ERROR', 'CANCELLED'):
        return dict(provider_status=status, kernel_id=saved['kernelId'])
    api.kernels_output(REF + '/1', path=str(RUN), file_pattern=r'^ACT054_CLOUD_NATIVE_EVIDENCE_PROBE[.]json$')
    if status != 'COMPLETE':
        return dict(provider_status=status, kernel_id=saved['kernelId'])
    result = read(RUN / RECEIPT)
    accepted = read(acceptance_path(REVISION))
    def digest(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()
    assert result == dict(status='ACT054_CLOUD_NATIVE_EVIDENCE_PASS', files=len(accepted['raw_files']),
                          completed_units=accepted['completed_units'], costs_new=accepted['costs_new'],
                          native_commits_sha256=digest(accepted['native_commits']),
                          trace_rows_sha256=digest(read(case(REVISION) / 'SCIENCE054.json')['new_results']),
                          scientific_calls=0, drive_writes=0)
    return dict(provider_status=status, kernel_id=saved['kernelId'], receipt=proof(RUN / RECEIPT),
                original_files_verified=result['files'], completed_units=len(result['completed_units']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=('check', 'submit', 'observe'))
    args = parser.parse_args()
    if args.operation == 'check':
        print(json.dumps(dict(source_bytes=len(build()[0].encode()), scientific_calls=0)))
    else:
        from research.kaggle_adapter_20261024.account import authenticated_api
        print(json.dumps(globals()[args.operation](authenticated_api())))
