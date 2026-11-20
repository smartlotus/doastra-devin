"""Accept the exact Kaggle archive-only version after its full Drive readback."""
import json
import sys

import operate_native_archive_003 as native


op = native.op
FOLDER = op.FOLDER / 'kaggle_publisher'
RECEIPT = 'NATIVE003_DRIVE_ACCEPTANCE.json'


def validate_receipt(receipt, expected, binding, result):
    audit = receipt['native_archive_audit']
    uploaded = dict({key: expected['archive'][key] for key in ('name', 'bytes', 'sha256')},
                    file_id=binding['reserved_drive_id'], provider_readback='FULL_BYTE_SHA256_PASS')
    if (receipt['schema'] != 'cloud-direct-write-v1' or receipt['status'] != 'FULL_BYTE_SHA256_PASS'
            or receipt['uploaded'] != uploaded or receipt['automatic_replay'] is not False
            or receipt['scientific_calls'] != 0
            or any(receipt[key] != expected[key] for key in ('archive', 'compute', 'compact_results', 'run_id', 'folder_id'))
            or audit['status'] != 'NATIVE_ARCHIVE_EXECUTION_RECOMPUTED_PASS'
            or audit['counts'] != result['cumulative_counts'] or audit['compared_units'] != 24
            or audit['OS_verified_workers'] != 40 or audit['complete_checkpoints'] != 16
            or audit['verified_members'] != len(expected['archive']['files'])
            or not native.validate_result(result, expected['expected_spec'])):
        raise ValueError('Full-byte publisher receipt does not prove the original native execution')


def observe(api, version):
    import requests
    from research.b1_remaining_kaggle_20261025.provider_snapshot import sdk_read
    from kagglesdk.kernels.types.kernels_api_service import (
        ApiGetKernelRequest, ApiGetKernelSessionStatusRequest, ApiListKernelSessionOutputRequest,
    )

    def request(kind):
        value = op.request(kind, binding['ref'])
        value.version_label = 'v' + str(version)
        return value

    binding = op.read(FOLDER / 'BINDING.json')
    draft = op.read(FOLDER / 'SAVE_RESPONSE.json')
    frozen = (FOLDER / 'notebook.ipynb').read_bytes()
    if op.sha(frozen) != binding['notebook_sha256']:
        raise ValueError('Frozen publisher notebook differs')
    actual = sdk_read(api, 'get_kernel', request(ApiGetKernelRequest))
    meta = actual.metadata

    def code(source):
        return [''.join(cell['source']) for cell in json.loads(source)['cells'] if cell['cell_type'] == 'code']

    if (meta.id != draft['kernelId'] or meta.ref != binding['ref']
            or meta.current_version_number != version or not meta.is_private
            or meta.enable_gpu or meta.enable_tpu or not meta.enable_internet
            or code(actual.blob.source) != code(frozen)):
        raise ValueError('Publisher version, source, CPU or privacy differs')
    status = sdk_read(api, 'get_kernel_session_status', request(ApiGetKernelSessionStatusRequest)).status.name
    publisher = dict(ref=meta.ref, kernel_id=meta.id, version=version, provider_status=status,
                     source_sha256=op.sha(actual.blob.source.encode()))
    if status != 'COMPLETE':
        return publisher
    with api.build_kaggle_client() as client:
        files = op.output_files(client.kernels.kernels_api_client, request(ApiListKernelSessionOutputRequest))
    if RECEIPT not in files:
        return dict(publisher, status='FULL_BYTE_RECEIPT_MISSING_RECONCILE_SAME_FILE_ID')
    body = bytearray()
    try:
        with requests.get(files[RECEIPT].url, stream=True, timeout=(15, 45)) as response:
            response.raise_for_status()
            for block in response.iter_content(8192):
                body.extend(block)
                if len(body) > 128 * 1024:
                    raise ValueError('Archive acceptance receipt exceeds compact bound')
    except requests.RequestException:
        raise RuntimeError('Could not read the compact publisher receipt') from None

    receipt = json.loads(body)
    expected = native.bound()
    result = op.read(op.FOLDER / native.RESULT)
    validate_receipt(receipt, expected, binding, result)
    acceptance = dict(status='NATIVE_QUALIFICATION_ACCEPTED', run_id=op.RUN,
                      binding=expected['expected_spec']['binding'], native_qualified=True, receipt=receipt,
                      publisher=publisher, automatic_replay=False, local_archive_download=False,
                      host_publisher_receipt_bytes=len(body), scientific_method_accepted=False)
    op.write(FOLDER / 'AB_A_DRIVE_RECEIPT.json', receipt)
    op.write(op.FOLDER / 'NATIVE_ACCEPTANCE.json', acceptance)
    return dict(publisher, status=acceptance['status'], uploaded=receipt['uploaded'])


if __name__ == '__main__':
    sys.path.insert(0, str(op.PROJECT))
    from research.kaggle_adapter_20261024.account import authenticated_api

    version = int(sys.argv[1])
    if version < 2:
        raise ValueError('A confirmed run version is required; v1 was a Quick Save')
    with op.writer():
        print(json.dumps(observe(authenticated_api(), version), allow_nan=False))
