"""Absolute Linux measurement deadline; standard library only."""
from contextlib import contextmanager
import signal
import sys
import time


@contextmanager
def until(deadline, *, fixture=False):
    if fixture:
        if time.time() >= deadline:
            raise TimeoutError('Qualification deadline')
        yield
        if time.time() >= deadline:
            raise TimeoutError('Qualification deadline')
        return
    if sys.platform != 'linux':
        raise ValueError('Actual Linux VM required')
    if signal.getitimer(signal.ITIMER_REAL)[0]:
        raise RuntimeError('Use a dedicated qualification process without another alarm')
    def expired(signum, frame):
        raise TimeoutError('Qualification absolute deadline')
    previous = signal.signal(signal.SIGALRM, expired)
    remaining = deadline - time.time()
    if remaining <= 0:
        signal.signal(signal.SIGALRM, previous)
        raise TimeoutError('Qualification deadline')
    signal.setitimer(signal.ITIMER_REAL, remaining)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
