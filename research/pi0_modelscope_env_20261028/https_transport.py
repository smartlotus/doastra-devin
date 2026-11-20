"""Bounded direct HTTPS transport with a verified TLS 1.2 compatibility fallback."""
from __future__ import annotations

import ssl
import math
import time
from urllib.error import URLError
from urllib.request import HTTPSHandler, ProxyHandler, build_opener


def open_direct(request, timeout):
    """Open without application proxies; retry only TLS negotiation with TLS 1.2.

    The fallback keeps normal certificate and hostname verification.  It is for
    the observed ``WRONG_VERSION_NUMBER`` class of endpoint/proxy negotiation
    failures and never changes OS routing or VPN/TUN state.
    """
    if not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('A positive finite connection timeout is required')
    started = time.monotonic()
    try:
        return build_opener(ProxyHandler({})).open(request, timeout=timeout)
    except (ssl.SSLError, URLError) as exc:
        reason = exc.reason if isinstance(exc, URLError) else exc
        if (not isinstance(reason, ssl.SSLError)
                or isinstance(reason, ssl.SSLCertVerificationError)
                or 'WRONG_VERSION_NUMBER' not in str(reason)):
            raise
        remaining = timeout - (time.monotonic() - started)
        if remaining <= 0:
            raise TimeoutError('Connection budget exhausted before TLS fallback') from exc
        context = ssl.create_default_context()
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        context.maximum_version = ssl.TLSVersion.TLSv1_2
        return build_opener(ProxyHandler({}), HTTPSHandler(context=context)).open(
            request, timeout=remaining
        )
