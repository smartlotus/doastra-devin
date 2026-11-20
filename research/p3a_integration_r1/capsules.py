"""Full checkpoint and sidecar writes using the same inventory as collection."""
from . import io


def save_checkpoint(store, path, state, max_bytes):
    import torch
    from research.state_robust_visual_control_20261018 import recovery_runtime as rt
    store.capacity(max_bytes + 65536)
    with store.atomic(path, max_bytes) as f:
        torch.save(state, f)
        f.flush()
    decoded = torch.load(path, map_location='cpu', weights_only=False)
    identity = rt.fingerprint(state)
    if identity != rt.fingerprint(decoded):
        raise ValueError('Full checkpoint readback differs')
    record = dict(step=state['step'], sha256=io.sha(path), state_identity=identity,
                  contract_digest=state['contract_digest'], bytes=path.stat().st_size)
    store.write(path.with_suffix('.json'), record)
    return record
