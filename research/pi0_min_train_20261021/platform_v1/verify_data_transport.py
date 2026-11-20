"""Local byte fixtures for the real pi0 descriptor/reassembly entry point."""
import copy
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile

from .binding import bind_delivered_data
from .cloud import unpack
from .data_transport import Boundary, SCHEMA, restore_dataset, validate_reference, verify_local_receipt
from research.pi0_min_train_20261021.core import write


def main():
    def audit(event, args):
        if event == 'socket.connect':
            raise AssertionError('Local fixture must not connect to a provider')
        if event == 'open' and isinstance(args[0], str):
            path = args[0].replace('\\', '/').lower()
            if '/.runtime/' in path and '/private/' in path:
                raise AssertionError('Local fixture must not read credentials')
    sys.addaudithook(audit)
    report = Path.cwd()/'reports/pi0_min_train_20261021'
    results = []
    checksum = lambda data: hashlib.sha256(data).hexdigest()
    with tempfile.TemporaryDirectory(prefix='pi0_sharded_', dir=report/'local_assets') as tmp:
        root = Path(tmp)
        stream = io.BytesIO()
        with tarfile.open(fileobj=stream, mode='w') as archive:
            data = b'fixture only; no scientific arrays'
            member = tarfile.TarInfo('fixture.txt')
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
        tar_bytes = stream.getvalue()
        objects, parts = {}, []
        for index, offset in enumerate(range(0, len(tar_bytes), 2048), 1):
            block = tar_bytes[offset:offset+2048]
            file_id = 'part_'+str(index)
            objects[file_id] = block
            parts.append(dict(index=index, offset=offset, bytes=len(block), sha256=checksum(block),
                              file_id=file_id, tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK'))
        artifact = dict(format='tar', bytes=len(tar_bytes), sha256=checksum(tar_bytes))
        descriptor = dict(transport_schema=SCHEMA, artifact=artifact, parts=parts)
        descriptor_bytes = json.dumps(descriptor, indent=2).encode()
        objects['real_descriptor'] = descriptor_bytes
        reference = dict(descriptor, descriptor=dict(file_id='real_descriptor', bytes=len(descriptor_bytes),
                         sha256=checksum(descriptor_bytes), tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK'))
        calls = []

        class API:
            def __init__(self, mapping):
                self.mapping = mapping

            def verify_bytes(self, file_id, sha256, size, output):
                calls.append(file_id)
                block = self.mapping[file_id]
                if len(block) != size or checksum(block) != sha256:
                    raise ValueError('Provider original bytes fail verification')
                for offset in range(0, size, 53):
                    output.write(block[offset:offset+53])
                return size

        def run(label, ref=None, mapping=None, boundary=None):
            folder = root/label
            folder.mkdir()
            result = restore_dataset(reference if ref is None else ref,
                                     lambda: API(objects if mapping is None else mapping),
                                     Boundary(lambda: None) if boundary is None else boundary,
                                     folder/'data.tar', folder/'descriptor.json', folder/'receipt.json')
            return folder, result

        def rejects(label, action, message=None):
            before = len(calls)
            try:
                action()
            except (ValueError, RuntimeError, FileNotFoundError) as error:
                if message is not None:
                    assert message in str(error), str(error)
                folder = root/label
                assert not (folder/'data.tar').exists()
                assert not (folder/'receipt.json').exists()
                results.append(dict(check=label, result='REFUSED', provider_calls=len(calls)-before))
            else:
                raise AssertionError(label+' was accepted')

        folder, receipt = run('valid')
        assert calls == ['real_descriptor']+[v['file_id'] for v in parts]
        assert (folder/'data.tar').read_bytes() == tar_bytes
        verify_local_receipt(reference, folder/'receipt.json')
        unpack(folder/'data.tar', root/'fresh_unpacked')
        assert (root/'fresh_unpacked/fixture.txt').read_bytes() == b'fixture only; no scientific arrays'
        results.append(dict(check='original_descriptor_first_and_exact_tar_new_root', result='PASS',
                            provider_calls=len(calls)))
        altered = copy.deepcopy(reference)
        altered['parts'][0]['file_id'] = 'host_json_copy'
        rejects('host_copy_differs_from_real_descriptor', lambda: run('host_copy_differs_from_real_descriptor', altered),
                'does not bind')
        corrupt = dict(objects, real_descriptor=b'bad')
        rejects('bad_descriptor', lambda: run('bad_descriptor', mapping=corrupt))
        corrupt = dict(objects)
        corrupt['part_2'] = b'bad'
        rejects('bad_part', lambda: run('bad_part', mapping=corrupt))
        reordered = copy.deepcopy(reference)
        reordered['parts'].reverse()
        rejects('wrong_order', lambda: run('wrong_order', reordered))
        missing = copy.deepcopy(reference)
        missing['parts'].pop()
        rejects('missing_part', lambda: run('missing_part', missing))
        masquerade = dict(reference, file_id='descriptor_as_tar')
        rejects('descriptor_as_tar', lambda: run('descriptor_as_tar', masquerade))
        unknown = dict(reference, transport_schema='unknown')
        rejects('unknown_schema', lambda: validate_reference(unknown))
        def expired():
            raise RuntimeError('EXPIRED_BOUNDARY')
        rejects('expired_before_descriptor', lambda: run('expired_before_descriptor', boundary=Boundary(expired)))
        boundary = Boundary(lambda: None)
        boundary.inflight = True
        rejects('inflight_boundary', lambda: boundary.ensure())
        bad_whole = copy.deepcopy(reference)
        bad_whole['artifact']['sha256'] = '0'*64
        remote = dict(objects)
        block = json.dumps({k: bad_whole[k] for k in ('transport_schema', 'artifact', 'parts')}).encode()
        remote['real_descriptor'] = block
        bad_whole['descriptor'].update(bytes=len(block), sha256=checksum(block))
        rejects('whole_tar_sha', lambda: run('whole_tar_sha', bad_whole, remote), 'TAR SHA differs')
        delivery = root/'delivery'
        delivery.mkdir()
        write(delivery/'manifest.json', {})
        write(delivery/'ADMISSION_RECEIPT.json', {})
        write(delivery/'DATASET_PROVIDER_REF.json', reference)
        interface = dict(transport_schema=SCHEMA, admission_success_status='fixed', selection_asset='data/selection.json')
        rejects('actual_receipt_required', lambda: bind_delivered_data(delivery, root/'absent', interface),
                'RECEIPT_REQUIRED')
        (folder/'data.tar').write_bytes(b'changed')
        rejects('receipt_requires_actual_archive_bytes', lambda: verify_local_receipt(reference, folder/'receipt.json'),
                'whole TAR required')
    result = dict(status='PI0_SHARDED_CONSUMER_LOCAL_BYTES_PASS', checks=results,
                  local_fixture_provider_reads=len(calls), actual_provider_calls=0,
                  actual_credentials_read=0, actual_VM_calls=0, actual_model_calls=0,
                  actual_data_consumed=False, scientific_fixture=False,
                  upstream_HTTP_qualification_reused='parts003/VERIFICATION.json')
    write(report/'SHARDED_CONSUMER_LOCAL_20261023_001.json', result)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
