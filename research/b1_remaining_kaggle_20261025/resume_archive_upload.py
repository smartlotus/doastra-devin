"""One explicit continuation of an existing, progressing Drive upload session.

Preserves the original 600-second window and stable file ID; never allocates a
replacement. No training or deletion. Transport details stay in private journals.
"""
import argparse
import re
import signal
import time
from .archive_retention import ROOT, BASE, binding, generation, read, write_once, reconcile


def confirmed_offset(code, range_header, previous, size):
    if code in (200, 201):
        return size
    if code != 308 or not re.fullmatch(r'bytes=0-\d+', range_header):
        raise ValueError('No verified upload prefix')
    offset = int(range_header.split('-')[1]) + 1
    if not previous < offset < size:
        raise ValueError('No new confirmed progress; preserve original attempt')
    return offset


def resume(index):
    from research.pusht_formal_act_20261024.runtime_assets.drive_transport import DriveAPI, LocalAuth, Store
    b = binding(index, require_archive=True)
    attempt = ROOT / BASE / f'unit{index:03d}'
    intent = read(attempt / 'INTENT.json')
    if intent != dict(binding=b, generation=generation(b), automatic_replay=False):
        raise ValueError('Original intent differs')
    journal = attempt / 'private/uploads' / ('b1-' + generation(b) + '.json')
    saved = read(journal)
    if any(saved.get(k) != v for k, v in dict(line='b1', generation=generation(b),
            parent=b['parent_id'], sha256=b['sha256'], bytes=b['bytes']).items()):
        raise ValueError('Original upload identity differs')
    if saved.get('status') != 'CHUNK_IN_FLIGHT' or not saved.get('upload_url'):
        raise ValueError('Only exact interrupted chunk session supported')
    remaining = (attempt / 'INTENT.json').stat().st_mtime + 600 - time.time()
    if remaining <= 0:
        raise TimeoutError('Original operation window exhausted')
    write_once(attempt / 'EXPLICIT_RESUME_001.json', dict(file_id=saved['file_id'],
        original_offset=saved['offset'], remaining_seconds=remaining,
        new_sessions_allowed=0, automatic_replay=False))
    def deadline(*unused):
        raise TimeoutError('Original operation window exhausted')
    signal.signal(signal.SIGALRM, deadline)
    signal.setitimer(signal.ITIMER_REAL, remaining)
    try:
        api = DriveAPI(LocalAuth())
        response = api.request('PUT', saved['upload_url'], expected=(200,201,308),
            headers={'Content-Length':'0', 'Content-Range':'bytes */'+str(b['bytes'])}, data=b'')
        code, header = response.status_code, response.headers.get('Range','')
        response.close()
        offset = confirmed_offset(code, header, saved['offset'], b['bytes'])
        write_once(attempt / 'EXPLICIT_RESUME_PROBE_001.json', dict(
            file_id=saved['file_id'], http_status=code, confirmed_bytes=offset))
        if read(journal) != saved:
            raise ValueError('Another writer changed original journal')
        # Store re-queries the same retained session; its no-progress guard remains.
        if offset < b['bytes']:
            provider = Store(api, private=attempt/'private').put(
                ROOT/b['archive'], 'b1', generation(b), b['sha256'], b['bytes'])
            if provider['file_id'] != saved['file_id']:
                raise ValueError('Stable file ID changed')
        result = reconcile(index, api)
        write_once(attempt / 'EXPLICIT_RESUME_RESULT_001.json', dict(
            status='ORIGINAL_SESSION_COMPLETED_AND_READBACK_VERIFIED',
            file_id=saved['file_id'], binding=result['binding']))
        print('ORIGINAL_SESSION_COMPLETED_AND_READBACK_VERIFIED', flush=True)
    except BaseException as exc:
        write_once(attempt / 'EXPLICIT_RESUME_ERROR_001.json', dict(error_type=type(exc).__name__,
                   automatic_replay=False))
        print(type(exc).__name__, flush=True)
        raise SystemExit(1) from None
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--index', type=int, required=True)
    resume(p.parse_args().index)
