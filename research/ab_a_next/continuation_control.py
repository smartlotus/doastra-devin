"""Explicit user pause and resume through the existing A-line STOP path."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path

from operate_cloud_audit import PROJECT, TASK

SCOPE = TASK / 'reports/ab_a_next'
OWNER = 'ab-a-next-user-continuation-control-v1'


@contextmanager
def control_lock():
    import msvcrt
    directory = PROJECT / '.runtime/ab_a_cloud/ab_a_next_continuation'
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / '.control.lock').open('a+b') as stream:
        stream.seek(0)
        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            yield
        finally:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def status():
    marker = SCOPE / 'STOP'
    value = None
    if marker.exists():
        try:
            value = json.loads(marker.read_bytes())
        except (ValueError, UnicodeError):
            pass
    owned = isinstance(value, dict) and value.get('schema') == OWNER and value.get('scope') == 'AB11.12_A_LINE'
    return dict(status='PAUSED' if marker.exists() else 'CONTINUATION_OPEN',
        scope='AB11.12_A_LINE', marker=str(marker), owned_marker=owned,
        paused_utc=value.get('paused_utc') if owned else None,
        automatic_launch=False, handoff=str(TASK / '.ops/PROJECT.md'))


def pause():
    SCOPE.mkdir(parents=True, exist_ok=True)
    marker = SCOPE / 'STOP'
    if not marker.exists():
        value = dict(schema=OWNER, scope='AB11.12_A_LINE',
            paused_utc=datetime.now(timezone.utc).isoformat(),
            reason='User requested stage closeout and suspension until an explicit resume instruction',
            resume_requires_explicit_user_instruction=True)
        with marker.open('xb') as stream:
            stream.write((json.dumps(value, indent=2) + '\n').encode())
    return status()


def resume():
    value = status()
    if value['status'] == 'CONTINUATION_OPEN':
        return value
    if not value['owned_marker']:
        raise ValueError('A different STOP owner must resolve its own marker')
    (SCOPE / 'STOP').unlink()
    return status()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=('pause', 'status', 'resume'))
    args = parser.parse_args()
    with control_lock():
        result = {'pause': pause, 'status': status, 'resume': resume}[args.operation]()
    print(json.dumps(result, ensure_ascii=False))
