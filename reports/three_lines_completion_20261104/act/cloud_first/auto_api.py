"""Continue the finite ACT queue without an interactive browser."""

import argparse
import json
import os
import subprocess
import time

import requests

from build_compute_cloud_input import TERMINAL, build, config_path, wait_for_compute
from accept_cloud import json_bytes, persist
from common import ROOT, lock, prepared, require_running_allowed, transaction
from pack_compute_cloud import observe as observe_pack, setup as setup_pack, submit as submit_pack
from transfer_compute_cloud import ProviderCommandError, run as transfer

RUNTIME = ROOT / '.runtime/act_cloud_first'


def choose_route():
    routes = dict.fromkeys((os.environ.get('HTTPS_PROXY'), 'http://127.0.0.1:1089',
                           'http://127.0.0.1:1091', None))
    for proxy in routes:
        try:
            with requests.Session() as session:
                session.trust_env = False
                if proxy:
                    session.proxies.update(http=proxy, https=proxy)
                for url in ('https://api.github.com/', 'https://api.kaggle.com/',
                            'https://www.googleapis.com/drive/v3/files'):
                    with session.get(url, timeout=(4, 7), stream=True, allow_redirects=False) as response:
                        if not 200 <= response.status_code < 500:
                            raise requests.ConnectionError('Provider route unavailable')
        except (requests.ConnectionError, requests.Timeout):
            continue
        for key in ('HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'ACT_DRIVE_PROXY',
                    'http_proxy', 'https_proxy', 'all_proxy', 'no_proxy'):
            os.environ.pop(key, None)
        os.environ['NO_PROXY'] = 'localhost,127.0.0.1' if proxy else '*'
        os.environ['ACT_DRIVE_PROXY'] = proxy or ''
        if proxy:
            os.environ.update(HTTP_PROXY=proxy, HTTPS_PROXY=proxy)
        return 'configured_proxy' if proxy else 'system_route'
    return None


def wait_for(observer, deadline, revision, label):
    last = None
    while time.monotonic() < deadline:
        state = observer()
        status = state['provider_status']
        if status != last:
            print(json.dumps(dict(event=label, revision=revision, provider_status=status)), flush=True)
            last = status
        if status in TERMINAL:
            if status != 'COMPLETE':
                raise RuntimeError(f'{label} ended at {status}. Reconcile the exact provider run.')
            return state
        time.sleep(30)
    raise TimeoutError(f'{label} deadline reached. Reconcile the same provider run.')


def ensure_compute(revision, deadline):
    from prepare import make
    from preflight_cloud import observe, stage_production, submit
    from provider import save

    require_running_allowed(revision)
    saved = transaction(revision) / 'SAVE_RESPONSE.json'
    if saved.is_file():
        return
    if transaction(revision).parent.exists():
        raise RuntimeError('GPU submission needs reconciliation before another Save.')
    package = prepared(revision)
    if not package.exists():
        make(revision, deferred_drive=True)
    if not (package / 'VERIFICATION.json').is_file():
        preflight = RUNTIME / f'frontier_cpu_production_{revision:03}'
        if not preflight.exists():
            stage_production(revision, preflight)
        if not (preflight / 'SAVE_RESPONSE.json').is_file():
            submit(revision, preflight, production=True)
        wait_for(lambda: observe(revision, preflight, production=True), deadline, revision, 'CPU_PREFLIGHT')
    save(revision)


def run_once(source_commit, deadline, max_batches):
    from autonomy import latest
    from finalize import finalize
    from research.kaggle_adapter_20261024.account import authenticated_api

    api = authenticated_api()
    last, prior = latest()
    pending = prior['formal_partition_after']['known_unexecuted']
    for _ in range(min(max_batches, pending)):
        if time.monotonic() >= deadline:
            raise TimeoutError('ACT queue deadline reached')
        revision = last + 1
        require_running_allowed(revision)
        ensure_compute(revision, deadline)
        path = config_path(revision)
        if not path.is_file():
            wait_for_compute(api, revision, min(14400, max(1, int(deadline - time.monotonic()))))
            persist(path, json_bytes(build(api, revision)))
        require_running_allowed(revision)
        _, _, pack_folder = setup_pack(path)
        if not pack_folder.exists():
            submit_pack(api, path)
        packed = wait_for(lambda: observe_pack(api, path), deadline, revision, 'KAGGLE_CLOUD_PACK')
        if 'archive' not in packed:
            raise RuntimeError(f'Cloud archive preparation failed at {packed.get("failed_stage")}')
        result = transfer(revision, source_commit, min(1800, max(1, int(deadline - time.monotonic()))))
        print(json.dumps(dict(event='BATCH_ACCEPTED', revision=revision, **result)), flush=True)
        last, prior = latest()
        if prior['formal_partition_after']['known_unexecuted'] == 0:
            break
    if prior['formal_partition_after']['known_unexecuted'] == 0:
        result = finalize(last)
        print(json.dumps(dict(event='ACT_QUEUE_COMPLETE', revision=last, delivery=result)), flush=True)


def run(source_commit, wall_seconds, max_batches):
    from autonomy import latest

    deadline = time.monotonic() + wall_seconds
    with lock(RUNTIME / '.api_automatic.lock'):
        start, _ = latest()
        while time.monotonic() < deadline:
            last, _ = latest()
            require_running_allowed(last + 1)
            try:
                route = choose_route()
                if route:
                    print(json.dumps(dict(event='PROVIDER_NETWORK_VERIFIED', route=route)), flush=True)
                    run_once(source_commit, deadline, max(0, max_batches - (last - start)))
                    return
            except (requests.ConnectionError, requests.Timeout, subprocess.TimeoutExpired) as error:
                print(json.dumps(dict(event='PROVIDER_NETWORK_RETRY', failure=type(error).__name__)), flush=True)
            except requests.HTTPError as error:
                if error.response.status_code not in (429, 500, 502, 503, 504):
                    raise
                print(json.dumps(dict(event='PROVIDER_NETWORK_RETRY', http=error.response.status_code)), flush=True)
            except ProviderCommandError as error:
                if not error.transient:
                    raise
                print(json.dumps(dict(event='PROVIDER_NETWORK_RETRY', failure=type(error).__name__)), flush=True)
            print(json.dumps(dict(event='WAITING_FOR_PROVIDER_NETWORK', revision=last + 1)), flush=True)
            for _ in range(6):
                require_running_allowed(latest()[0] + 1)
                if time.monotonic() >= deadline:
                    break
                time.sleep(min(10, deadline - time.monotonic()))
    raise TimeoutError('ACT queue deadline reached. Reconcile its saved provider identities.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-commit', required=True)
    parser.add_argument('--wall-seconds', type=int, default=7 * 24 * 3600)
    parser.add_argument('--max-batches', type=int, default=106)
    args = parser.parse_args()
    if not 0 < args.wall_seconds <= 7 * 24 * 3600 or not 0 < args.max_batches <= 106:
        parser.error('The queue needs a finite wall time and batch bound')
    try:
        run(args.source_commit, args.wall_seconds, args.max_batches)
    except requests.RequestException as error:
        status = getattr(error.response, 'status_code', None)
        raise SystemExit(f'Provider request failed ({type(error).__name__}, HTTP {status})') from None
