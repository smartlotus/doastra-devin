"""Reconcile a stable Store file ID through bounded GETs only, never reupload."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

from publish_assets import load_json, prepare, sha


def range_readback(api, module, state, events):
    """Verify the entire known object via4MiB GET ranges, max2 tries per range."""
    checksum = hashlib.sha256()
    for start in range(0, state['bytes'], 4*1024*1024):
        end = min(start+4*1024*1024, state['bytes'])-1
        expected = f'bytes {start}-{end}/{state["bytes"]}'
        for attempt in range(2):
            try:
                response = api.request('GET', module.API+'files/'+module.identifier(state['file_id']),
                    expected=(206,), params={'alt':'media'},
                    headers={'Range':f'bytes={start}-{end}', 'Cache-Control':'no-cache'}, stream=True)
                data = bytearray()
                try:
                    if response.headers.get('Content-Range') != expected:
                        raise ValueError('Provider range differs')
                    for block in response.iter_content(512*1024):
                        data.extend(block)
                        if len(data) > end-start+1:
                            raise ValueError('Range exceeded requested bound')
                finally:
                    response.close()
                if len(data) != end-start+1:
                    raise ValueError('Truncated provider range')
                checksum.update(data)
                events.append(dict(start=start, end=end, attempt=attempt+1, status='RANGE_BYTES_READ'))
                break
            except Exception as error:
                events.append(dict(start=start, end=end, attempt=attempt+1,
                                   error_type=type(error).__name__))
                if attempt == 1 or isinstance(error, ValueError):
                    raise
                time.sleep(1)
    if checksum.hexdigest() != state['sha256']:
        raise ValueError('Full concatenated provider SHA differs')
    return state['bytes']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', type=Path, required=True)
    parser.add_argument('--short-token', type=Path, required=True)
    parser.add_argument('--private', type=Path, required=True)
    parser.add_argument('--receipt', type=Path, required=True)
    parser.add_argument('--range-readback', action='store_true')
    args = parser.parse_args()
    if args.receipt.exists():
        raise FileExistsError('Preserve original readback attempt')
    request = load_json(args.request)
    module, namespace, source = prepare(request)
    journal = args.private/'uploads'/(request['line']+'-'+request['generation']+'.json')
    result = dict(schema='doastra.storage.get_reconciliation.v1',
        observed_at_utc=datetime.now(timezone.utc).isoformat(),
        request_sha256=sha(args.request), case_id=request['case_id'],
        line=request['line'], generation=request['generation'], attempts=[],
        provider_writes=0, worker_activation_proven=False)
    with module.lock(journal.with_suffix('.lock')):
        state = load_json(journal)
        asset = request['asset']
        if any(state[k] != v for k, v in dict(sha256=asset['sha256'],
                bytes=asset['bytes'], line=request['line'],
                generation=request['generation'], parent=namespace['parent_id']).items()):
            raise ValueError('Original transfer identity mismatch')
        api = module.DriveAPI(module.ShortAuth(args.short_token))
        for attempt in range(1 if args.range_readback else 3):
            try:
                meta = api.metadata(state['file_id'])
                if (int(meta.get('size', -1)) != state['bytes'] or
                        meta.get('md5Checksum') != state['md5'] or
                        state['parent'] not in meta.get('parents', []) or
                        meta.get('appProperties', {}).get('sha256') != state['sha256']):
                    raise ValueError('Provider metadata differs')
                if args.range_readback:
                    result['range_attempts'] = []
                    count = range_readback(api, module, state, result['range_attempts'])
                else:
                    count = api.verify_bytes(state['file_id'], state['sha256'], state['bytes'])
                if count != state['bytes']:
                    raise ValueError('Provider length differs')
                receipt = dict(file_id=state['file_id'], parent_id=state['parent'],
                    line=state['line'], generation=state['generation'], bytes=count,
                    sha256=state['sha256'], tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK',
                    committed_at_utc=datetime.now(timezone.utc).isoformat())
                state.update(status='COMMITTED', receipt=receipt)
                module.save(journal, state)
                result.update(status='STABLE_ID_GET_FULL_SHA_RECONCILED', provider_receipt=receipt)
                result['attempts'].append(dict(attempt=attempt+1, status='FULL_SHA_PASS'))
                break
            except Exception as error:
                # No raw requests URL, response body or credential enters reports.
                item = dict(attempt=attempt+1, error_type=type(error).__name__)
                if isinstance(error, module.TransportError) and str(error).startswith('PROVIDER_HTTP_'):
                    item['http_status'] = str(error).removeprefix('PROVIDER_HTTP_')
                result['attempts'].append(item)
                if isinstance(error, ValueError) or item.get('http_status') in {'401','403','404'}:
                    break
                if attempt < 2:
                    time.sleep(attempt+1)
    result.setdefault('status', 'NOT_CONFIRMED_ORIGINAL_JOURNAL_PRESERVED')
    with args.receipt.open('x', encoding='utf8') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps(result))
    return 0 if 'provider_receipt' in result else 1


if __name__ == '__main__':
    raise SystemExit(main())
