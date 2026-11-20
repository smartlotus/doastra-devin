"""Initial short credential only; does not implement or bypass T1 renewal."""
import json
import math
import os
from pathlib import Path
import tempfile
import time

SCOPES = {'https://www.googleapis.com/auth/drive.readonly',
          'https://www.googleapis.com/auth/drive.file'}


def validate(raw, *, now, minimum_validity_seconds):
    # Errors deliberately never include source text, token values or parser text.
    try:
        value = json.loads(raw)
    except (TypeError, ValueError):
        raise ValueError('Malformed short credential') from None
    if not isinstance(value, dict) or set(value) != {'access_token', 'expires_at_epoch', 'scopes'}:
        raise ValueError('Short credential fields only; no refresh credential')
    token, expiry, scopes = value['access_token'], value['expires_at_epoch'], value['scopes']
    if not isinstance(token, str) or not token or any(c.isspace() for c in token):
        raise ValueError('Invalid short token')
    if (not isinstance(scopes, list) or not all(isinstance(s, str) for s in scopes)
            or len(scopes) != len(SCOPES) or set(scopes) != SCOPES):
        raise ValueError('Exact original Drive scopes required')
    if any(type(v) not in (int, float) or not math.isfinite(v)
           for v in (now, expiry, minimum_validity_seconds)):
        raise ValueError('Finite actual credential lifetime required')
    # Initial admission stays beyond original DataLifetime's renewal boundary.
    if minimum_validity_seconds < 1320 or expiry - now < minimum_validity_seconds:
        raise ValueError('Insufficient initial lifetime; original renewal still required')
    return value


def bootstrap(label, *, minimum_validity_seconds, output_root):
    """Return a private /tmp base and nonsecret receipt; caller binds original T1.

    No default label or lifetime: a prospective host binding must supply both.
    The returned base is not a ready exchange and must never be archived.
    """
    if os.name != 'posix' or not Path('/kaggle/working').is_dir():
        raise RuntimeError('Kaggle runtime required')
    if not isinstance(label, str) or not label.strip():
        raise ValueError('Explicit attached Secret label required')
    output = Path(output_root).resolve()
    working = Path('/kaggle/working').resolve()
    if not output.is_relative_to(working):
        raise ValueError('Explicit Kaggle output directory required')
    from kaggle_secrets import UserSecretsClient
    try:
        raw = UserSecretsClient().get_secret(label)
    except Exception:
        raise RuntimeError('Attached Kaggle Secret unavailable') from None
    value = validate(raw, now=time.time(), minimum_validity_seconds=minimum_validity_seconds)
    base = Path(tempfile.mkdtemp(prefix='doastra-b1-private-', dir='/tmp'))
    private = base/'private'
    private.mkdir(mode=0o700)
    slot = private/'access.json'
    # Exclusive write; no overwrite or automatic credential refresh.
    fd = os.open(slot, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        json.dump(value, f, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    return base, dict(status='INITIAL_SECRET_STAGED_NOT_T1_ADMISSION',
        expires_at_epoch=value['expires_at_epoch'], contains_refresh_token=False,
        provider_persistence_verified=False, renewal_verified=False)
