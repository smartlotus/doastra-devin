"""Process-local TLS route selection; no credentials, settings writes or retries."""
import ipaddress
import os
from urllib.parse import urlsplit
import requests

OAUTH='https://oauth2.googleapis.com/token'
CONNECT_SECONDS=10
READ_SECONDS=20


def resolve_route(proxies,route_mode='AUTO_EXISTING'):
    if route_mode not in {'AUTO_EXISTING','DIRECT','EXISTING_LOOPBACK_PROXY'}:
        raise ValueError('Explicit supported process route required')
    if not proxies:
        if route_mode=='EXISTING_LOOPBACK_PROXY':raise ValueError('Configured loopback proxy absent')
        return {},'DIRECT_WHEN_NO_SYSTEM_PROXY'
    if route_mode=='DIRECT':
        raise ValueError('Configured proxy exists; refusing an implicit route change')
    proxy=proxies.get('https') or proxies.get('all')
    parsed=urlsplit(proxy or '');host=parsed.hostname or '';loop=host=='localhost'
    if not loop:
        try:loop=ipaddress.ip_address(host).is_loopback
        except ValueError:pass
    if not loop or parsed.scheme not in {'http','https'} or not parsed.port:
        raise ValueError('Existing configured proxy is not an allowed loopback route')
    return {'http':proxy,'https':proxy},'EXISTING_USER_LOOPBACK_PER_SESSION'


def make_session(*,route_mode='AUTO_EXISTING',connect_seconds=CONNECT_SECONDS,read_seconds=READ_SECONDS):
    if type(connect_seconds) not in (int,float) or not 1<=connect_seconds<=10:
        raise ValueError('Connect/handshake operation bound must be1..10 seconds')
    if type(read_seconds) not in (int,float) or not 1<=read_seconds<=90:
        raise ValueError('Read operation bound must be1..90 seconds')
    proxies,selected=resolve_route(requests.utils.get_environ_proxies(OAUTH),route_mode)
    class BoundedSession(requests.Session):
        def request(self,method,url,**kwargs):
            kwargs['timeout']=(connect_seconds,read_seconds)
            return super().request(method,url,**kwargs)
    session=BoundedSession();session.trust_env=False;session.proxies=proxies
    session.verify=os.environ.get('REQUESTS_CA_BUNDLE') or os.environ.get('CURL_CA_BUNDLE') or True
    session.doastra_route=selected
    session.doastra_timeouts=(connect_seconds,read_seconds)
    return session
