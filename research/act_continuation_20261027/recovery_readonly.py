"""Root-operated GET-only original ACT persistence discovery/readback; no retries.

Uses original Store.api/ShortAuth. Root supplies its existing fresh short access.
Never initializes namespaces, uploads, refreshes OAuth, launches or changes ledgers.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re
from .audit import audit
from .integration import ROOT, REPORT, pinned

PARENT = '1Ss9vx_ny_PLJc7ZaIiZV7fQJS0HwMaTr'
TRANSPORT = ROOT / 'research/pusht_formal_act_20261024/runtime_assets/drive_transport.py'
TRANSPORT_SHA = '77961ab7581281f27f08dd2dbf61a9e7525c808a9e5dde5867a7f20b60eb59aa'
API = 'https://www.googleapis.com/drive/v3/files'
LIST_CAP = 2 * 1024**2
FETCH_CAP = 64 * 1024**2


def save(path, value):
    with Path(path).open('x', encoding='utf8') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def identities():
    evidence = audit()
    expected = {generation: dict(kind=kind, unit=row['unit']['id'])
                for row in evidence['search_only_objects']
                for kind, generation in row['generations'].items()}
    expected[evidence['qualification_generation_search_only']] = dict(kind='QUALIFICATION', unit=None)
    context = {key:evidence[key] for key in ('provider', 'original_notebook_sha256',
        'source_packet_sha256', 'continuation_sha256', 'potential_units_canonical_sha256')}
    context['parent'] = PARENT
    context['transport_sha256'] = TRANSPORT_SHA
    return context, expected


def checked_row(row, expected):
    name = row.get('name', '')
    if not isinstance(name, str):
        return None
    generation, separator, checksum = name.rpartition('-')
    if generation not in expected:
        return None
    properties = row.get('appProperties', {})
    size = int(row.get('size', -1))
    file_id = row.get('id', '')
    if (not separator or not re.fullmatch('[0-9a-f]{64}', checksum)
            or not re.fullmatch('[A-Za-z0-9_-]{1,160}', file_id)
            or PARENT not in row.get('parents', []) or size < 1
            or properties.get('doastra_line') != 'mainline'
            or properties.get('sha256') != checksum
            or row.get('mimeType') == 'application/vnd.google-apps.folder'):
        raise ValueError('Matching original generation has inconsistent metadata')
    return dict(file_id=file_id, generation=generation, sha256=checksum, bytes=size,
                **expected[generation])


def list_once(store, output):
    context, expected = identities()
    parent = store.api.metadata(PARENT)
    if (parent.get('id') != PARENT or parent.get('mimeType') != 'application/vnd.google-apps.folder'
            or parent.get('appProperties', {}).get('doastra_line') != 'mainline'):
        raise ValueError('Original namespace identity differs')
    response = store.api.request('GET', API, params={
        'q': f"'{PARENT}' in parents and trashed = false and name contains 'eval384'",
        'fields': 'nextPageToken,files(id,name,size,parents,appProperties,mimeType)',
        'pageSize': 1000, 'spaces': 'drive'}, stream=True)
    raw = bytearray()
    try:
        for block in response.iter_content(65536):
            if len(raw)+len(block) > LIST_CAP:
                raise ValueError('Listing body bound exceeded')
            raw.extend(block)
    finally:
        response.close()
    (output / 'LISTING.private.json').write_bytes(raw)
    page = json.loads(raw)
    rows = page.get('files', [])
    if not isinstance(rows, list) or len(rows) > 1000:
        raise ValueError('Listing row bound exceeded')
    candidates = [candidate for row in rows if (candidate := checked_row(row, expected)) is not None]
    if len({r['file_id'] for r in candidates}) != len(candidates):
        raise ValueError('Duplicate provider stable ID')
    result = dict(status='CANDIDATE_METADATA_ONLY_NOT_SCIENTIFIC_ACCEPTANCE', context=context,
        listed_count=len(rows), listing_complete=not bool(page.get('nextPageToken')),
        listing_pages_read=1, candidates=candidates, raw_bytes=len(raw),
        raw_sha256=hashlib.sha256(raw).hexdigest(), next_legal_case=None,
        interpretation='ABSENCE_IS_NOT_ZERO_EXECUTION; GENERATION_ALONE_DOES_NOT_ATTRIBUTE_TO004')
    save(output / 'LISTING.json', result)
    return result


def fetch_one(store, listing, file_id, output):
    context, expected = identities()
    listing = Path(listing)
    value = json.loads(listing.read_bytes())
    if value['context'] != context:
        raise ValueError('Original discovery context differs')
    raw = pinned(listing.with_name('LISTING.private.json'), value['raw_sha256'])
    rows = [checked_row(row, expected) for row in json.loads(raw)['files']]
    found = [row for row in rows if row and row['file_id'] == file_id]
    if len(found) != 1 or found[0] not in value['candidates']:
        raise ValueError('Unique original listed candidate required')
    row = found[0]
    if row['bytes'] > FETCH_CAP:
        raise ValueError('Object exceeds fixed64MiB read bound; explicit separate plan required')
    if checked_row(store.api.metadata(file_id), expected) != row:
        raise ValueError('Candidate changed since listing')
    # Failed or partial files remain evidence; never rename them to verified.
    path = output / 'ORIGINAL.partial'
    with path.open('xb') as stream:
        count = store.api.verify_bytes(file_id, row['sha256'], row['bytes'], stream)
    if count != row['bytes'] or checked_row(store.api.metadata(file_id), expected) != row:
        raise ValueError('Original readback length or final metadata differs')
    path.rename(output / 'ORIGINAL.bin')
    result = dict(status='FULL_ORIGINAL_BYTES_READBACK_NOT_SCIENTIFIC_ACCEPTANCE',
        context=context, object=row, bytes=count, next_legal_case=None,
        interpretation='REQUIRES_ORIGINAL_INTENT_ARCHIVE_AND_DEPLOYMENT_RECONCILIATION')
    save(output / 'READBACK.json', result)
    return result


def make_store(access, output):
    pinned(TRANSPORT, TRANSPORT_SHA)
    spec = importlib.util.spec_from_file_location('act004_readonly_original_transport', TRANSPORT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    access = Path(access).resolve()
    access.relative_to(ROOT.resolve())
    # Store construction is inert. Do not call namespace()/bind_namespace()/put().
    return module.Store(module.DriveAPI(module.ShortAuth(access)), private=output / 'unused_store')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['list', 'fetch'])
    parser.add_argument('--access', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--listing', type=Path)
    parser.add_argument('--file-id')
    args = parser.parse_args()
    output = args.output.resolve()
    output.relative_to(REPORT.resolve())
    identities()  # Fail on changed originals before auth or output creation.
    output.mkdir(parents=True, exist_ok=False)
    save(output / 'INTENT.json', dict(command=args.command, context=identities()[0],
        list_pages_max=1, list_body_max=LIST_CAP, fetch_bytes_max=FETCH_CAP,
        provider_methods=['GET'], automatic_retry=False))
    store = None
    try:
        store = make_store(args.access, output)
        result = list_once(store, output) if args.command == 'list' else fetch_one(
            store, args.listing, args.file_id, output)
        print(json.dumps(dict(status=result['status'], next_legal_case=None)))
    except Exception as error:
        save(output / 'ERROR.json', dict(status='READ_FAILED_UNKNOWN_PRESERVED',
            error_type=type(error).__name__ if type(error).__name__ in
            {'ValueError','FileNotFoundError','TransportError','PermissionError','OSError','TypeError'} else 'OtherError',
            next_legal_case=None))
        print('READ_FAILED_UNKNOWN_PRESERVED')
        return 1
    finally:
        if store is not None:
            store.api.session.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
