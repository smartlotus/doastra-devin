"""Validate an owned runtime against the authenticated official inventory."""
import ipaddress
from urllib.parse import urlparse


def runtime_host(session, assignments):
    matches = [a for a in assignments if a.endpoint == session.endpoint]
    if len(matches) != 1:
        raise ValueError('Owned endpoint must occur exactly once in official inventory')
    assignment = matches[0]
    accelerator = getattr(assignment.accelerator, 'value', assignment.accelerator)
    if accelerator not in ('NONE', '', None):
        raise ValueError('Owned CPU assignment unexpectedly has an accelerator')
    official = assignment.runtime_proxy_info.url
    if session.url.rstrip('/') != official.rstrip('/'):
        raise ValueError('Local runtime address differs from official owned assignment')
    parsed = urlparse(official)
    host = parsed.hostname
    if (parsed.scheme != 'https' or not host or parsed.username or parsed.password
            or parsed.port not in (None, 443) or parsed.fragment):
        raise ValueError('Official runtime requires an HTTPS address without user credentials')
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        if '.' not in host or host.endswith(('.localhost', '.local')):
            raise ValueError('Official runtime hostname is not a public DNS name')
    else:
        if not address.is_global:
            raise ValueError('Official runtime address is not public')
    return host
