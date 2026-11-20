"""Unrun observer revision: renew read windows, retain the run's hard deadline.

This helper is not a launcher, daemon or patch to the closed C4 observer.
The caller supplies the original allocation's hard deadline. A network timeout
is not a proven process wall-time bound; the existing controller remains owner
of the absolute stop deadline.
"""
import math
import time


def bind_read_budget(original_request, hard_deadline, *, clock=time.time,
                     request_seconds=60.0, operation_deadline=None):
    if not math.isfinite(hard_deadline) or not 0 < request_seconds <= 180:
        raise ValueError('Finite original hard deadline and bounded request required')
    if operation_deadline is not None and not math.isfinite(operation_deadline):
        raise ValueError('Finite operation deadline required')

    def bounded(*args, **kwargs):
        now = clock()
        end = min(now + request_seconds, hard_deadline,
                  operation_deadline if operation_deadline is not None else hard_deadline)
        remaining = end - now
        if remaining <= 0:
            raise TimeoutError('Original C4 hard/operation deadline exhausted')
        connect = min(5.0, remaining / 3.0)
        read = min(20.0, remaining * 2.0 / 3.0)
        # Respect an already narrower finite caller timeout.
        previous = kwargs.get('timeout')
        if previous is not None:
            if isinstance(previous, (int, float)):
                previous = (previous, previous)
            if not isinstance(previous, tuple) or len(previous) != 2 or any(
                    not isinstance(x, (int, float)) or not math.isfinite(x) or x <= 0
                    for x in previous):
                raise ValueError('Finite positive caller timeout required')
            connect, read = min(connect, previous[0]), min(read, previous[1])
        kwargs['timeout'] = (connect, read)
        return original_request(*args, **kwargs)

    return bounded
