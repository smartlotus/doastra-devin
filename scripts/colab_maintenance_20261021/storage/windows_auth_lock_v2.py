"""Windows existing-file exclusion only; no credentials, OAuth or event replay.

An owner may adopt this independent helper in a new frozen producer. It does
not replace a final audit or claim an OAuth event. Call it before producer
intent creation, then create that intent exclusively while holding the lock.
"""
import ctypes
from ctypes import wintypes
from contextlib import contextmanager
import math
from pathlib import Path
import time


class AuthLockFailure(OSError):
    def __init__(self, code, attempts, classification, elapsed):
        super().__init__(code, classification)
        self.native_winerror = code
        self.attempts = attempts
        self.classification = classification
        self.elapsed_seconds = elapsed
        self.native_error_history = []


def classification(code):
    return {32: 'SHARING_VIOLATION', 33: 'LOCK_VIOLATION',
            2: 'FILE_NOT_FOUND', 3: 'PATH_NOT_FOUND',
            5: 'ACCESS_DENIED'}.get(code, 'OTHER_WIN32_ERROR')


def native_api():
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                       ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD,
                       wintypes.HANDLE]
    create.restype = wintypes.HANDLE
    close = kernel.CloseHandle
    close.argtypes = [wintypes.HANDLE]
    close.restype = wintypes.BOOL
    return create, close


@contextmanager
def existing_auth_lock(path, *, max_wait_seconds=0, deadline_epoch,
                       access_expiry_epoch, required_validity_seconds,
                       poll_seconds=0.05):
    """Retry only error 32/33 before any producer intent/read/POST.

    Both the protocol deadline and access expiry bound a monotonic wait.
    The caller retains the existing exclusive bridge event claim throughout.
    Expiry is a safety limit, not permission to skip the ordinary producer
    validity checks or retry an event that already has a final audit.
    """
    values = [max_wait_seconds, deadline_epoch, access_expiry_epoch,
              required_validity_seconds, poll_seconds]
    if not all(math.isfinite(v) for v in values):
        raise ValueError('Finite time bounds required')
    if max_wait_seconds < 0 or required_validity_seconds < 0 or not 0 < poll_seconds <= 1:
        raise ValueError('Invalid time bounds')
    path = str(Path(path).resolve())
    create, close = native_api()
    start = time.monotonic()
    wall = time.time()
    allowance = min(max_wait_seconds, deadline_epoch - wall,
                    access_expiry_epoch - wall - required_validity_seconds)
    if allowance < 0:
        raise AuthLockFailure(0, 0, 'DEADLINE_OR_EXPIRY_EXHAUSTED', 0)
    stop = start + allowance
    attempts = 0
    errors = []
    while True:
        if (attempts and time.monotonic() >= stop) or time.time() >= min(
                deadline_epoch, access_expiry_epoch - required_validity_seconds):
            error = AuthLockFailure(last_error if attempts else 0, attempts, 'WAIT_BUDGET_EXHAUSTED', time.monotonic()-start)
            error.native_error_history = errors
            raise error
        attempts += 1
        ctypes.set_last_error(0)
        handle = create(path, 0xC0000000, 0, None, 3, 0x80, None)
        # Capture immediately; no logging, other API, or Python filesystem call.
        last_error = ctypes.get_last_error()
        if handle != ctypes.c_void_p(-1).value:
            if time.time() >= min(deadline_epoch, access_expiry_epoch-required_validity_seconds):
                close(handle)
                error=AuthLockFailure(0,attempts,'DEADLINE_OR_EXPIRY_EXHAUSTED',time.monotonic()-start)
                error.native_error_history=errors
                raise error
            try:
                yield dict(attempts=attempts, native_error_history=errors, waited_seconds=time.monotonic()-start,
                           prior_contention=attempts > 1, last_winerror=0)
            finally:
                if not close(handle):
                    code = ctypes.get_last_error()
                    raise AuthLockFailure(code, attempts, 'CLOSE_HANDLE_FAILED',
                                          time.monotonic() - start)
            return
        elapsed = time.monotonic() - start
        errors.append(dict(attempt=attempts, winerror=last_error, phase='CREATE_FILE', elapsed_seconds=elapsed))
        if last_error not in (32, 33):
            error = AuthLockFailure(last_error, attempts, classification(last_error), elapsed)
            error.native_error_history = errors
            raise error
        remaining = stop - time.monotonic()
        if remaining <= 0:
            error = AuthLockFailure(last_error, attempts, 'WAIT_BUDGET_EXHAUSTED', elapsed)
            error.native_error_history = errors
            raise error
        time.sleep(min(poll_seconds, remaining))
