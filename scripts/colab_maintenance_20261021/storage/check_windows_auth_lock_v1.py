"""Local Windows lock counterexamples using dummy files; no network/grant read."""
import ctypes
import hashlib
import json
from pathlib import Path
import tempfile
import threading
import time
import windows_auth_lock_v1 as lock

ROOT = Path(__file__).resolve().parents[3]
REPORT = ROOT/'reports/colab_maintenance_20261021/storage'


def main():
    results = []
    def args(wait=0):
        return dict(max_wait_seconds=wait, deadline_epoch=time.time()+3,
                    access_expiry_epoch=time.time()+10, required_validity_seconds=1)
    def failure(name, path, expected, wait=0):
        started = time.monotonic()
        try:
            with lock.existing_auth_lock(path, **args(wait)):
                raise AssertionError('Unexpected success')
        except lock.AuthLockFailure as error:
            assert error.native_winerror == expected, vars(error)
            if expected not in (32, 33): assert error.attempts == 1
            results.append(dict(case=name, winerror=error.native_winerror,
                                classification=error.classification,
                                attempts=error.attempts, elapsed=time.monotonic()-started,
                                PASS=True))
    private = REPORT/'.private'
    with tempfile.TemporaryDirectory(prefix='lock_only_fixture_', dir=private) as tmp:
        directory = Path(tmp); path = directory/'dummy.lock'; path.write_bytes(b'')
        with lock.existing_auth_lock(path, **args()) as receipt:
            assert receipt['attempts'] == 1
            results.append(dict(case='native_64bit_handle_open_close', PASS=True, **receipt))
        create, close = lock.native_api()
        handle = create(str(path), 0xC0000000, 0, None, 3, 0x80, None)
        assert handle != ctypes.c_void_p(-1).value
        try:
            failure('sharing_conflict_zero_wait', path, 32)
            failure('sharing_conflict_bounded_timeout', path, 32, .12)
        finally: assert close(handle)
        ready = threading.Event()
        def holder():
            h = create(str(path), 0xC0000000, 0, None, 3, 0x80, None)
            assert h != ctypes.c_void_p(-1).value
            ready.set(); time.sleep(.15); assert close(h)
        thread = threading.Thread(target=holder); thread.start(); assert ready.wait(2)
        with lock.existing_auth_lock(path, **args(.6)) as receipt:
            assert receipt['attempts'] > 1
            results.append(dict(case='same_call_wait_acquires_after_release', PASS=True, **receipt))
        thread.join()
        failure('missing_file_native', directory/'absent.lock', 2)
        failure('missing_directory_native', directory/'absent'/'auth.lock', 3)
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.SetFileAttributesW.argtypes = [ctypes.c_wchar_p, ctypes.c_ulong]
        assert kernel.SetFileAttributesW(str(path), 1)
        try: failure('readonly_attribute_access_denied_native', path, 5, .6)
        finally: assert kernel.SetFileAttributesW(str(path), 0x80)
        try:
            with lock.existing_auth_lock(path, max_wait_seconds=1,
                    deadline_epoch=time.time()-1, access_expiry_epoch=time.time()+10,
                    required_validity_seconds=0):
                raise AssertionError('Expired deadline accepted')
        except lock.AuthLockFailure as error:
            assert error.attempts == 0
            results.append(dict(case='expired_deadline_no_open', PASS=True))
        try:
            with lock.existing_auth_lock(path, max_wait_seconds=1,
                    deadline_epoch=time.time()+10, access_expiry_epoch=time.time()+1,
                    required_validity_seconds=2):
                raise AssertionError('Expired reserve accepted')
        except lock.AuthLockFailure as error:
            assert error.attempts == 0
            results.append(dict(case='insufficient_expiry_reserve_no_open', PASS=True))
    output = dict(schema='doastra.storage.windows_auth_lock_local.v1',
                  observed_epoch=time.time(), status='PASS', tests=len(results), cases=results,
                  helper_sha256=hashlib.sha256((Path(__file__).with_name('windows_auth_lock_v1.py')).read_bytes()).hexdigest(),
                  native_33_reproduced=False, native_access_denied_reason='dummy file READONLY attribute, not production ACL',
                  network_calls=0, OAuth_POSTs=0, grant_reads=0, production_lock_mutations=0)
    destination=REPORT/'WINDOWS_AUTH_LOCK_LOCAL_136.json'
    with destination.open('x', encoding='utf8') as stream:
        json.dump(output, stream, indent=2); stream.write('\n')
    print(json.dumps(output))


if __name__ == '__main__': main()
