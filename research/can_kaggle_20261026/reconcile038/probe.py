"""Read-only original035 reconciliation. No create, download, launch, or replay."""
import argparse
import contextlib
import datetime
import io
import json
from pathlib import Path

REF = 'lotus30/can-reset-successor035-input'
ROOT = Path(__file__).resolve().parents[3]


def failure(exc):
    # Exception strings may contain signed URLs; retain type and HTTP status only.
    return dict(error_type=type(exc).__name__,
                http_status=getattr(getattr(exc, 'response', None), 'status_code', None))


def summary(row):
    return {key: getattr(row, key, None) for key in
            ('id', 'ref', 'is_private', 'current_version_number', 'total_bytes')}


def describe(api):
    from kagglesdk.datasets.types.dataset_api_service import ApiGetDatasetRequest
    req = ApiGetDatasetRequest()
    req.owner_slug, req.dataset_slug = REF.split('/')
    with api.build_kaggle_client() as client:
        return summary(client.datasets.dataset_api_client.get_dataset(req))


def probe(api, expected, describe_fn=describe, index_fn=None):
    if index_fn is None:
        from research.b1_remaining_kaggle_20261025.dataset_transport import indexed_files
        index_fn = indexed_files
    result = dict(ref=REF, status='UNKNOWN_RECONCILE_NO_REPLAY',
                  automatic_replay=False, kernel_admitted=False, byte_readback=False)
    listing = dict(complete=False, pages=0, examined=0, matches=[])
    result['own_inventory'] = listing
    token = None
    seen = set()
    try:
        for _ in range(12):
            response = api.dataset_list_with_response(mine=True, page_token=token, page_size=100)
            if response is None:
                raise ValueError('Own inventory unavailable')
            listing['pages'] += 1
            rows = response.datasets or []
            listing['examined'] += len(rows)
            listing['matches'].extend(summary(row) for row in rows if row.ref == REF)
            token = response.next_page_token
            if not token:
                listing['complete'] = True
                break
            if token in seen:
                raise ValueError('Repeated cursor')
            seen.add(token)
        else:
            raise ValueError('Inventory exceeded twelve pages')
    except Exception as exc:
        listing['failure'] = failure(exc)
    try:
        meta = describe_fn(api)
        result['metadata'] = meta
        if meta.get('ref') != REF or type(meta.get('id')) is not int or meta['id'] <= 0:
            raise ValueError('Metadata identity unconfirmed')
        result['status'] = 'ORIGINAL_OBJECT_EXISTS_BYTES_UNVERIFIED'
        if meta.get('is_private') is True and meta.get('current_version_number') == 1:
            actual = index_fn(api, REF+'/1')
            result['version1_index'] = actual
            result['index_matches_staging'] = actual == expected
            if actual == expected:
                result['status'] = 'PRIVATE_VERSION1_INDEX_MATCHES_BYTES_UNVERIFIED'
    except Exception as exc:
        result['metadata_or_index_failure'] = failure(exc)
    if result['status'] == 'UNKNOWN_RECONCILE_NO_REPLAY' and listing['matches']:
        result['status'] = 'OWN_INVENTORY_MATCH_METADATA_UNCONFIRMED'
    # Even exhaustive no-match + 403/404 cannot establish transaction non-creation.
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    output = Path(args.output).resolve()
    scope = ROOT/'reports/can_kaggle_20261026/reconcile038'
    if output.parent != scope or output.exists():
        raise ValueError('Fresh report directly inside reconcile038 required')
    stage = json.loads((ROOT/'.runtime/can_live035/stage/STAGING.json').read_text())
    if stage['input_ref'] != REF:
        raise ValueError('Original035 stage identity required')
    expected = {name: row['bytes'] for name, row in stage['files'].items()}
    from research.kaggle_adapter_20261024.account import authenticated_api
    with contextlib.redirect_stdout(io.StringIO()):
        api = authenticated_api()
        original = api.with_retry
        api.with_retry = lambda function, *args, **kwargs: original(function, max_retries=1)
        try:
            result = probe(api, expected)
        finally:
            api.with_retry = original
    result['observed_at'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    temporary = ROOT/'.runtime/can_live035/publish/temporary'
    # Names/stat only: never parse resumable journals containing signed URLs/tokens.
    result['local_upload_state'] = [dict(name=p.relative_to(temporary).as_posix(),
        directory=p.is_dir(), bytes=p.stat().st_size if p.is_file() else None)
        for p in temporary.glob('*/*')]
    result['local_upload_state_note'] = 'Empty journals and current permissions do not prove historical non-creation'
    with output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps(dict(status=result['status'], report=str(output))))


if __name__ == '__main__':
    main()
