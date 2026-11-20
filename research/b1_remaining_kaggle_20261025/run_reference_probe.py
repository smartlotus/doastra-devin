"""Single-connection supervisor for the frozen mounted-reference001 probe.

Opens ONE CDP bridge (the user approves the Chrome debugging connection
once), proves the live authenticated stop route, dispatches through the
frozen one-attempt boundary, polls provider status to a terminal state,
exercises the stop route only on deadline, and verifies typed quota
release. Download/acceptance stay with the existing frozen CLIs; this
module adds only the control-session integration.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from research.pusht_formal_act_20261024.portable_unit.manifest import atomic
from research.kaggle_adapter_20261024.account import authenticated_api
from research.kaggle_adapter_20261024.cdp_stop_route import (
    ControlUnavailable, ServiceClient, probe_control, stop_session, verify_stop_route)
from .reference_dispatch import SLUG, NOTEBOOK_SHA, dispatch
from .reference_outputs import TERMINAL

ROOT = Path(__file__).resolve().parents[2]
SDK = ROOT / '.runtime/kaggle_adapter_20261024/venv/Scripts/python.exe'


def query(ref, timeout):
    """Same provider_snapshot call observe_mounted_reference.query makes."""
    import subprocess
    process = subprocess.run([str(SDK), '-B', '-m',
        'research.b1_remaining_kaggle_20261025.provider_snapshot', '--ref', ref],
        cwd=ROOT, capture_output=True, text=True, encoding='utf-8', timeout=timeout)
    if process.returncode:
        raise RuntimeError('Provider snapshot unavailable')
    return json.loads(process.stdout)
BASE = ROOT / '.runtime/b1_remaining_kaggle_20261025/mounted_reference001'
SESSION_DEADLINE_SECONDS = 2400.0   # provider session_timeout_seconds in the save request
STOP_DECISION_GRACE = 600.0         # provider-side allocation grace before we force stop
POST_STOP_WINDOW = 600.0            # bounded wait for terminal after a stop


def quota_seconds(api):
    with api.build_kaggle_client() as client:
        q = client.kernels.kernels_api_client.get_accelerator_quota_statistics().gpu_quota
    return {k: getattr(q, k).total_seconds()
            for k in ('time_used', 'time_reserved', 'total_time_allowed')}


def _status_of(value):
    row = value.get('status')
    status = row.get('status') if isinstance(row, dict) else row
    return status if isinstance(status, str) and status else 'QUERY_UNKNOWN_NOT_TERMINAL'


def run(destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    api = authenticated_api()
    atomic(destination / 'INTENT.json', dict(
        scope='B1_SEGMENT003_MOUNTED_REFERENCE_QUAL001', ref=SLUG,
        notebook_sha256=NOTEBOOK_SHA, single_cdp_connection=True,
        session_deadline_seconds=SESSION_DEADLINE_SECONDS,
        stop_decision_grace_seconds=STOP_DECISION_GRACE,
        post_stop_window_seconds=POST_STOP_WINDOW,
        observed_utc=datetime.now(timezone.utc).isoformat()))

    with ServiceClient() as bridge:
        control = probe_control(bridge)
        atomic(destination / 'CONTROL_PROBE.json', control)
        submission = dispatch(api, verify_stop_route=lambda slug, sha: verify_stop_route(slug, sha, bridge=bridge))
        atomic(destination / 'DISPATCH.json', submission)

        stop_receipt = None
        control_lost_at = None
        terminal = None
        terminal_snapshot = None
        delay = 30.0
        log = (destination / 'STATUS_LOG.jsonl').open('x', encoding='utf-8')
        try:
            while True:
                elapsed = time.monotonic() - started
                if terminal is not None:
                    break
                if elapsed > SESSION_DEADLINE_SECONDS + STOP_DECISION_GRACE + POST_STOP_WINDOW:
                    break
                try:
                    value = query(submission['ref'], 120)
                except Exception as error:
                    row = dict(elapsed_seconds=elapsed,
                               status='QUERY_UNKNOWN_NOT_TERMINAL',
                               error_type=type(error).__name__)
                else:
                    status = _status_of(value)
                    row = dict(elapsed_seconds=elapsed, status=status)
                    atomic(destination / 'LAST_SNAPSHOT.json', value)
                    if status in TERMINAL:
                        terminal = status
                        terminal_snapshot = value
                        log.write(json.dumps(row) + '\n')
                        break
                if (stop_receipt is None and control_lost_at is None
                        and elapsed > SESSION_DEADLINE_SECONDS + STOP_DECISION_GRACE):
                    try:
                        stop_receipt = stop_session(SLUG, bridge=bridge)
                    except ControlUnavailable as error:
                        control_lost_at = dict(elapsed_seconds=elapsed,
                                               error=str(error))
                    atomic(destination / 'STOP_DECISION.json',
                           dict(stop_receipt=stop_receipt, control_lost=control_lost_at,
                                observed_utc=datetime.now(timezone.utc).isoformat()))
                log.write(json.dumps(row) + '\n')
                log.flush()
                time.sleep(min(delay, 120.0))
                delay = min(120.0, delay * 2)
        finally:
            log.close()

    quota = quota_seconds(api)
    result = dict(
        scope='B1_SEGMENT003_MOUNTED_REFERENCE_QUAL001_SUPERVISION',
        submission=submission, provider_status=terminal,
        stop_exercised=stop_receipt is not None, stop_receipt=stop_receipt,
        control_lost=control_lost_at,
        quota_after=quota,
        reserved_release_verified=(quota['time_reserved'] == 0.0),
        acceptance_pending=True, automatic_replay=False,
        observed_utc=datetime.now(timezone.utc).isoformat())
    atomic(destination / 'SUPERVISION_RESULT.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Frozen probe dispatch supervisor')
    parser.add_argument('--destination', required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.destination), ensure_ascii=False, indent=2))
