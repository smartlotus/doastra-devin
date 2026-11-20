"""Follow the accepted ACT queue and publish its verified compact final results."""

import argparse
from contextlib import ExitStack
import errno
import json
import subprocess
import time

import requests

from auto_api import RUNTIME, choose_route
from autonomy import latest
from common import lock, require_running_allowed
from transfer_compute_cloud import ProviderCommandError


def follow(wall_seconds):
    deadline = time.monotonic() + wall_seconds
    previous = None
    with lock(RUNTIME / '.final_delivery_follow.lock'):
        while time.monotonic() < deadline:
            last, record = latest()
            pending = record['formal_partition_after']['known_unexecuted']
            state = 'WAITING_FOR_LAST_ACCEPTANCE' if pending else 'WAITING_FOR_QUEUE_RELEASE'
            if state != previous:
                print(json.dumps(dict(event=state, last_accepted=last, remaining=pending)), flush=True)
                previous = state
            if pending:
                require_running_allowed(last + 1)
                time.sleep(30)
                continue
            with ExitStack() as owned:
                try:
                    owned.enter_context(lock(RUNTIME / '.api_automatic.lock'))
                except OSError as error:
                    if error.errno not in (errno.EACCES, errno.EAGAIN):
                        raise
                    time.sleep(10)
                    continue
                try:
                    if choose_route() is None:
                        time.sleep(30)
                        continue
                    from finalize import finalize

                    result = finalize(last)
                    print(json.dumps(dict(event='ACT_FINAL_RESULTS_PUBLISHED', **result)), flush=True)
                    return result
                except (requests.ConnectionError, requests.Timeout, subprocess.TimeoutExpired) as error:
                    print(json.dumps(dict(event='FINAL_DELIVERY_NETWORK_RETRY', failure=type(error).__name__)), flush=True)
                except requests.HTTPError as error:
                    if error.response.status_code not in (429, 500, 502, 503, 504):
                        raise
                    print(json.dumps(dict(event='FINAL_DELIVERY_NETWORK_RETRY', http=error.response.status_code)), flush=True)
                except ProviderCommandError as error:
                    if not error.transient:
                        raise
                    print(json.dumps(dict(event='FINAL_DELIVERY_NETWORK_RETRY', failure=type(error).__name__)), flush=True)
                except requests.RequestException as error:
                    if type(error) is not requests.RequestException or str(error) != 'ACT Drive archive metadata unavailable':
                        raise
                    print(json.dumps(dict(event='FINAL_DELIVERY_NETWORK_RETRY', failure='DRIVE_METADATA_UNAVAILABLE')), flush=True)
            time.sleep(30)
    raise TimeoutError('Final delivery follower reached its bounded deadline.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wall-seconds', type=int, default=7 * 24 * 3600)
    args = parser.parse_args()
    if not 0 < args.wall_seconds <= 7 * 24 * 3600:
        parser.error('A finite wall time of at most seven days is required')
    try:
        follow(args.wall_seconds)
    except requests.RequestException as error:
        status = getattr(error.response, 'status_code', None)
        raise SystemExit(f'Final provider read failed ({type(error).__name__}, HTTP {status})') from None
