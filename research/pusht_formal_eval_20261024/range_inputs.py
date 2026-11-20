"""Use the bound provider API and existing closed-range restoration."""
from types import SimpleNamespace
from research.b1_range_restore_20261024 import restore


def restore_input(reference, target, api, boundary, bounded=None):
    if boundary is None:
        raise ValueError('Original evaluation access boundary required')
    if bounded is None:
        from eval_io_common import bounded
    # These definitions belong to the exact transport already SHA-verified by
    # Publisher.from_manifest; reuse its authenticated API without another login.
    definitions = api.verify_bytes.__func__.__globals__
    module = SimpleNamespace(API=definitions['API'], identifier=definitions['identifier'])
    return restore(reference, target, SimpleNamespace(api=api, module=module), boundary, bounded)
