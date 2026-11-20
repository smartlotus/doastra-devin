"""Publish an exact asset through the existing Store, using access-only auth.

No login, refresh, namespace creation, allocation or worker activation. The caller
owns a private journal directory and supplies an immutable request. Failures keep
the original Store journal; this wrapper never retries a write.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import re


def sha(path):
    checksum = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block := stream.read(8 * 1024 * 1024):
            checksum.update(block)
    return checksum.hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def exact_file(path, expected_sha, expected_bytes=None):
    path = Path(path).resolve(strict=True)
    if not re.fullmatch('[a-f0-9]{64}', expected_sha):
        raise ValueError('Invalid exact SHA256')
    if expected_bytes is not None and (type(expected_bytes) is not int or
            expected_bytes < 1 or path.stat().st_size != expected_bytes):
        raise ValueError('File size differs from request')
    if sha(path) != expected_sha:
        raise ValueError('File SHA256 differs from request')
    return path


def prepare(request):
    """Read real source/manifest/asset bytes, stopping at the provider boundary."""
    if 'case_path' in request:
        case_path = exact_file(request['case_path'], request['case_sha256'])
        if load_json(case_path)['case_id'] != request['case_id']:
            raise ValueError('Case ID differs from frozen case')
    if 'evidence_path' in request:
        evidence_path = exact_file(request['evidence_path'], request['evidence_sha256'])
        bundle = load_json(evidence_path)['bundle']
        if (bundle['case_id'] != request['case_id'] or
                any(bundle[k] != request['asset'][k] for k in ('sha256', 'bytes'))):
            raise ValueError('Asset differs from frozen evidence bundle')
    transport = exact_file(request['transport_path'], request['transport_sha256'])
    namespace_path = exact_file(request['namespace_path'], request['namespace_sha256'])
    namespace = load_json(namespace_path)
    line = request['line']
    if (namespace != dict(schema='doastra.drive.namespace.v1', line=line,
            parent_id=namespace.get('parent_id'), app_property_key='doastra_line',
            app_property_value=line) or
            not re.fullmatch('[A-Za-z0-9_-]{1,160}', namespace.get('parent_id', ''))):
        raise ValueError('Namespace identity differs from line')
    asset = request['asset']
    source = exact_file(asset['path'], asset['sha256'], asset['bytes'])
    if not re.fullmatch('[A-Za-z0-9_-]{1,160}', request['generation']):
        raise ValueError('Invalid immutable generation')
    spec = importlib.util.spec_from_file_location('storage_bound_transport', transport)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if line not in module.LINES:
        raise ValueError('Transport does not support requested line')
    return module, namespace, source


def publish(request, access_path, private):
    module, namespace, source = prepare(request)
    # ShortAuth validates the exact access-only schema and real expiry. Never
    # instantiate LocalAuth: this helper cannot refresh or export credentials.
    auth = module.ShortAuth(access_path)
    auth.bearer()
    store = module.Store(module.DriveAPI(auth), private=private)
    store.bind_namespace(namespace, request['line'])
    asset = request['asset']
    return store.put(source, request['line'], request['generation'],
                     asset['sha256'], asset['bytes'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', type=Path, required=True)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--short-token', type=Path)
    parser.add_argument('--private', type=Path)
    parser.add_argument('--receipt', type=Path, required=True)
    args = parser.parse_args()
    if args.receipt.exists():
        raise FileExistsError('Receipt exists; reconcile original attempt')
    request = load_json(args.request)
    result = dict(schema='doastra.storage.asset_binding.v1',
        observed_at_utc=datetime.now(timezone.utc).isoformat(),
        request_sha256=sha(args.request), case_id=request['case_id'],
        line=request['line'], generation=request['generation'],
        transport_sha256=request['transport_sha256'],
        namespace_sha256=request['namespace_sha256'],
        asset={k: request['asset'][k] for k in ('sha256', 'bytes')},
        worker_activation_proven=False, model_loads=0, optimizer_updates=0)
    try:
        if args.check_only:
            prepare(request)
            result['status'] = 'REAL_FILE_INITIALIZATION_PASS_EXTERNAL_PROVIDER_BOUNDARY'
        else:
            if args.short_token is None or args.private is None:
                raise ValueError('Explicit access-only file and private journal required')
            # Do not create a private directory with assumed DrvFS permissions.
            # Caller protects and verifies it before this invocation.
            if not args.private.is_dir():
                raise ValueError('Verified private journal directory must already exist')
            result['provider_receipt'] = publish(request, args.short_token, args.private)
            result['status'] = 'PROVIDER_FULL_SHA_ASSET_COMMITTED_NOT_WORKER_ACTIVE'
    except Exception as error:
        result.update(status='NOT_COMPLETED_RECONCILE_ORIGINAL_JOURNAL',
                      error_type=type(error).__name__)
        reason = str(error)
        if (re.fullmatch(r'PROVIDER_HTTP_[0-9]{3}', reason) or
                reason in {'PROVIDER_IO_UNKNOWN_RECONCILE_NO_AUTOMATIC_WRITE_RETRY',
                           'SHORT_TOKEN_RENEWAL_REQUIRED_BY_LOCAL_CONTROLLER',
                           'Upload made no progress; reconcile, do not loop writes'}):
            result['reason'] = reason
        # Raw exceptions may contain provider URLs or credential contents.
    with args.receipt.open('x', encoding='utf8') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps(result))
    return 0 if 'error_type' not in result else 1


if __name__ == '__main__':
    raise SystemExit(main())
