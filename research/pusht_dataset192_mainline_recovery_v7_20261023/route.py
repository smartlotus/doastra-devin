"""Bind existing OAuth and Drive routes once; never mutate system settings."""
import hashlib
import json
from urllib.request import getproxies
import requests

from scripts.colab_maintenance_20261021.storage.windows_tls_route_v1 import resolve_route, OAUTH


def observe():
    values = getproxies()
    host = values.get('https') or values.get('http') or None
    if host and '://' not in host:
        host = 'http://' + host
    return host, requests.utils.get_environ_proxies(OAUTH)


def selected(observation):
    host, oauth_proxies = observation
    resolved, label = resolve_route(oauth_proxies, 'AUTO_EXISTING')
    oauth = resolved.get('https') or None
    if host != oauth:
        raise ValueError('Configured OAuth and Drive routes differ')
    return host, 'DIRECT' if host is None else 'EXISTING_LOOPBACK_PROXY', label


class FrozenRoute:
    def __init__(self, transport, producer, observer=observe):
        self.transport, self.producer, self.observer = transport, producer, observer
        self.route, self.mode, self.label = selected(observer())
        if transport.route() != self.route:
            raise ValueError('Existing GET transport selected another route')
        self.fingerprint = hashlib.sha256(json.dumps(
            dict(route=self.route, mode=self.mode), sort_keys=True).encode()).hexdigest()

    def check(self):
        current, mode, label = selected(self.observer())
        if (current, mode, label) != (self.route, self.mode, self.label):
            raise ValueError('Process route changed; no automatic fallback')
        if self.transport.route() != self.route:
            raise ValueError('GET transport route changed')

    def export(self, audit_path, **kwargs):
        self.check()
        # The unchanged legacy boundary passes DIRECT. This new scope explicitly
        # replaces that default with the recorded process route, before the call.
        kwargs['route_mode'] = self.mode
        return self.producer(audit_path, **kwargs)

    def session(self):
        self.check()
        session = self.transport.plain_session()
        # Match S's existing CA policy; neither default TLS nor configured trust
        # is disabled when the user's existing loopback route is selected.
        import os
        session.verify = os.environ.get('REQUESTS_CA_BUNDLE') or os.environ.get('CURL_CA_BUNDLE') or True
        return session

    def receipt(self):
        return dict(policy='PROCESS_FROZEN_EXISTING_ROUTE_V7', mode=self.mode,
                    route_label=self.label, route_fingerprint=self.fingerprint,
                    OAuth_and_GET_same_route=True, route_drift_refused=True,
                    automatic_fallback=False, TLS_verification_enabled=True,
                    global_settings_changed=False)
