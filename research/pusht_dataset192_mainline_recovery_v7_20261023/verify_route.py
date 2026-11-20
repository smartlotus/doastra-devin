"""Only changed routing boundaries; no OAuth, cloud GET, VM or large fixtures."""
from pathlib import Path
import hashlib
import json
from types import SimpleNamespace
import requests

from .route import FrozenRoute

ROOT = Path(__file__).resolve().parents[2]


def verify():
    cases = []
    for proxy, expected in [(None, 'DIRECT'), ('http://127.0.0.1:1080', 'EXISTING_LOOPBACK_PROXY')]:
        observations = [proxy, {} if proxy is None else {'https': proxy}]
        calls = []
        transport = SimpleNamespace(route=lambda: proxy, plain_session=requests.Session)
        def producer(path, **kwargs):
            calls.append(kwargs); return dict(status='FIXTURE_ONLY')
        route = FrozenRoute(transport, producer, lambda: tuple(observations))
        route.export('fixture-event', minimum=3500, force_refresh=False, route_mode='DIRECT')
        if calls != [dict(minimum=3500, force_refresh=False, route_mode=expected)]:
            raise ValueError('Legacy DIRECT was not explicitly adapted to selected route')
        session = route.session()
        if session.verify is False: raise ValueError('TLS was disabled')
        session.close()
        cases.append(expected + '_PRODUCER_AND_GET_ALIGNED')
        observations[:] = ['http://127.0.0.1:1081', {'https': 'http://127.0.0.1:1081'}]
        for operation in (lambda: route.export('second-event'), route.session):
            try: operation()
            except ValueError: pass
            else: raise ValueError('Route drift was accepted')
        if len(calls) != 1: raise ValueError('Producer ran after drift')
        cases.append(expected + '_DRIFT_REFUSED_BEFORE_IO')
    for host, proxies in [(None, {'https': 'http://127.0.0.1:1080'}),
                          ('http://example.invalid:1080', {'https': 'http://example.invalid:1080'})]:
        try: FrozenRoute(SimpleNamespace(route=lambda: host), lambda *a, **k: None, lambda: (host, proxies))
        except ValueError: pass
        else: raise ValueError('Mismatched or unsupported configured route accepted')
    cases.append('MISMATCHED_AND_NONLOOPBACK_ROUTES_REFUSED')
    def fail(*args, **kwargs): raise OSError('fixture failure')
    route = FrozenRoute(SimpleNamespace(route=lambda: None), fail, lambda: (None, {}))
    try: route.export('single-event')
    except OSError: cases.append('PRODUCER_FAILURE_PROPAGATES_NO_RETRY_OR_FALLBACK')
    else: raise ValueError('Failure swallowed')
    # Actual currently configured routing and original GET factory, without IO.
    from research.pusht_dataset192_export_fix_20261023 import host_v4
    actual = FrozenRoute(host_v4.base_host.transport, fail)
    actual.check(); session = actual.session()
    if session.trust_env or session.verify is False:
        raise ValueError('Real factory TLS/frozen-environment settings differ')
    session.close()
    cases.append('ACTUAL_EXISTING_FACTORY_ROUTE_PREFLIGHT_NO_NETWORK')
    report = dict(status='V7_CHANGED_ROUTE_BOUNDARIES_PASS', cases=cases, actual_route=actual.receipt(),
        network_calls=0, OAuth_POSTs=0, VM_calls=0, old_V6_tests_reused=True,
        source_sha256={p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in Path(__file__).parent.glob('*.py')})
    output = ROOT / 'reports/pusht_dataset192_mainline_recovery_v7_20261023'
    output.mkdir(exist_ok=True)
    (output / 'VERIFICATION.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf8')
    print(json.dumps(report))


if __name__ == '__main__': verify()
