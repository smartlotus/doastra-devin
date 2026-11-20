"""Project-local Kaggle authentication and read-only quota inspection."""
import contextlib
import io
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PRIVATE = ROOT / '.runtime/kaggle_adapter_20261024/private'


def authenticated_api():
    token = (PRIVATE / 'access_token').read_text(encoding='utf-8').strip()
    if not token or any(c.isspace() for c in token):
        raise ValueError('Invalid local token format')
    os.environ['KAGGLE_API_TOKEN'] = token
    os.environ['KAGGLE_CONFIG_DIR'] = str(PRIVATE)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()
    return api


def inspect_account():
    api = authenticated_api()
    with api.build_kaggle_client() as client:
        quota = client.kernels.kernels_api_client.get_accelerator_quota_statistics()
    return {'username': api.config_values['username'], 'quota': normalized_quota(quota),
            'scientific_jobs_started': 0}


def normalized_quota(quota):
    """Serialize SDK durations without losing whole days or corrupting fractions."""
    value = quota.to_dict()
    for name in ('gpu', 'tpu'):
        item = getattr(quota, name + '_quota', None)
        if item is None:
            continue
        target = value.setdefault(name + 'Quota', {})
        for attr, key in (('time_used', 'timeUsed'), ('time_reserved', 'timeReserved'),
                          ('total_time_allowed', 'totalTimeAllowed'),
                          ('minimum_time_allowed', 'minimumTimeAllowed')):
            duration = getattr(item, attr, None)
            if duration is not None:
                target[key] = format(duration.total_seconds(), '.12g') + 's'
    return value


if __name__ == '__main__':
    try:
        print(json.dumps(inspect_account(), ensure_ascii=False, indent=2))
    except BaseException as exc:
        print(json.dumps({'error_type': type(exc).__name__, 'http_status':
                         getattr(getattr(exc, 'response', None), 'status_code', None)}))
        raise SystemExit(1)
