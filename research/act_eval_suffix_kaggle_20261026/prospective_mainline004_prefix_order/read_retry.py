"""Bounded retry of the original GET-only Contents.download."""
import time

IO_UNKNOWN = 'PROVIDER_IO_UNKNOWN_RECONCILE_NO_AUTOMATIC_WRITE_RETRY'


def contents_class(original, transport_error, deadline, *, clock=time.monotonic,
                   wait=time.sleep):
    """No actor.tick/PUT replay; deadline supplied from original run budget."""
    class ReadRetryContents(original):
        def download(self, path, target):
            attempt = 0
            while True:
                try:
                    return super().download(path, target)
                except transport_error as error:
                    # Authentication, HTTP, metadata and content-integrity failures propagate.
                    # Only a bounded requests-I/O failure inside this GET-only method retries;
                    # a long-lived host must ride out route outages, but never past the run
                    # deadline that the caller supplied. Writes are never retried here.
                    delay = min(30, 2 ** attempt)
                    if (str(error) != IO_UNKNOWN
                            or deadline - clock() < 40 + delay):
                        raise
                    attempt += 1
                    wait(delay)
    return ReadRetryContents
