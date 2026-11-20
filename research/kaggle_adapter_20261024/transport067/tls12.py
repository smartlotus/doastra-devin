"""One read-only protocol diagnostic; original Range/ETag/SHA controls unchanged.

No new retries, TLS verification bypass, credentials on argv, or provider writes.
The top-level policy also executes in the spawned Windows worker interpreter.
"""
from research.kaggle_adapter_20261024.transport043 import read_chunk as original

_base_config = original.previous.curl_config

def bounded_tls12(response, seconds, cap):
    config = _base_config(response, seconds, cap)
    # Both min and max are explicit: tlsv1.2 alone permits later TLS versions.
    return config + 'tlsv1.2\ntls-max = "1.2"\nhttp1.1\n'

original.previous.curl_config = bounded_tls12

if __name__ == '__main__':
    raise SystemExit(original.main())
