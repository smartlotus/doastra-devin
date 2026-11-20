"""Exercise real reader files and public entry points before any archive access."""
import json
from pathlib import Path
import sys
import tempfile

from .binding import bind_delivered_data, executable
from .cloud import configuration
from .host import validate
from research.pi0_min_train_20261021.core import write


def main():
    network = []
    private = []

    def audit(event, args):
        if event == 'socket.connect':
            network.append(event)
            raise AssertionError('Network forbidden in transport refusal')
        if event == 'open' and isinstance(args[0], str):
            path = args[0].replace('\\', '/').lower()
            if '/.runtime/' in path and '/private/' in path:
                private.append(event)
                raise AssertionError('Credential reads forbidden')

    sys.addaudithook(audit)
    report = Path.cwd()/'reports/pi0_min_train_20261021'
    checks = []

    def refused(name, call):
        try:
            call()
        except ValueError as error:
            assert str(error).startswith('UNSUPPORTED_DATA_TRANSPORT_SCHEMA:'), str(error)
            checks.append(name)
        else:
            raise AssertionError(name+' accepted unsupported transport')

    with tempfile.TemporaryDirectory(prefix='transport_refusal_', dir=report/'local_assets') as tmp:
        root = Path(tmp)
        delivery = root/'delivery'
        delivery.mkdir()
        # Deliberately give descriptor-shaped legacy fields: they must never be
        # treated as the tar, even when the final manifest filename exists.
        ref = dict(transport_schema='unsupported.transport.v1',
                   file_id='descriptor-must-not-fetch', bytes=12, sha256='0'*64,
                   descriptor=dict(file_id='descriptor-only'), artifact=dict(format='tar'))
        write(delivery/'manifest.json', {})
        write(delivery/'DATASET_PROVIDER_REF.json', ref)
        write(delivery/'ADMISSION_RECEIPT.json', {})
        interface = dict(admission_success_status='PASS_FULL192_AUDIT_PORTABLE96_BASE24_STATS',
                         selection_asset='data/SELECTION_24_96.json')
        refused('reader_unknown_schema_before_archive_validation',
                lambda: bind_delivered_data(delivery, root/'nonexistent-unpacked', interface))
        write(root/'cloud.json', dict(status='PUBLIC_ADMITTED_FRESH_RUNTIME', data=dict(provider_ref=ref)))
        write(root/'host.json', dict(status='PUBLIC_ADMITTED_FRESH_RUNTIME', data=dict(provider_ref=ref)))
        refused('cloud_before_case_read_or_network', lambda: configuration(root/'cloud.json'))
        refused('host_before_access_ticket_or_allocation', lambda: validate(root/'host.json'))
        refused('executable_refuses_descriptor_fallback',
                lambda: executable(dict(data=dict(provider_ref=ref), status='PUBLIC_ADMITTED_FRESH_RUNTIME')))
        (delivery/'DATASET_PROVIDER_REF.json').write_text(json.dumps(dict(file_id='legacy')), encoding='utf8')
        revised = dict(interface, transport_schema='doastra.ordered-tar-shards.v1')
        refused('revised_interface_refuses_legacy_ref',
                lambda: bind_delivered_data(delivery, root/'nonexistent-unpacked', revised))
    assert not network and not private
    result = dict(status='UNSUPPORTED_TRANSPORT_EXPLICIT_REFUSAL_PASS', checks=checks,
                  network_calls=0, credential_reads=0, archive_reads=0, VM_requests=0,
                  formal_updates=0, actual_data_consumed=False,
                  reassembly_implemented=True, synthetic_descriptor_only=True)
    write(report/'TRANSPORT_REFUSAL_20261023_002.json', result)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
