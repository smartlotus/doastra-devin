"""Complete optimizer-boundary capsules with tensor-level serialization verification."""
import hashlib
import os
from pathlib import Path
import random
import uuid
import numpy as np


def fingerprint(value):
    import torch
    h = hashlib.sha256()
    def add(v):
        h.update(type(v).__name__.encode())
        if isinstance(v, torch.Tensor):
            a = v.detach().cpu().contiguous().numpy()
            h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
        elif isinstance(v, np.ndarray):
            h.update(str(v.dtype).encode()); h.update(str(v.shape).encode()); h.update(v.tobytes())
        elif isinstance(v, dict):
            for k in sorted(v, key=lambda k: (type(k).__name__, str(k))):
                add(k); add(v[k])
        elif isinstance(v, (list, tuple)):
            h.update(str(len(v)).encode())
            for x in v: add(x)
        else:
            h.update(repr(v).encode())
    add(value)
    return h.hexdigest()


def rng():
    import torch
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(s):
    import torch
    random.setstate(s["python"]); np.random.set_state(s["numpy"]); torch.set_rng_state(s["torch"].cpu())
    if s["cuda"]:
        torch.cuda.set_rng_state_all([v.cpu() for v in s["cuda"]])


def payload(step, policy, opt, sched, sampler, identity, elapsed, platform):
    return dict(step=step, model=policy.state_dict(), optimizer=opt.state_dict(),
                scheduler=sched.state_dict(), sampler=sampler.state(), rng=rng(),
                identity=identity, elapsed=elapsed, platform=platform,
                sampled_windows=step*16, scaler=None, precision="fp32")


def save(path, value):
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    with temp.open("xb") as f:
        torch.save(value, f); f.flush(); os.fsync(f.fileno())
    loaded = torch.load(temp, map_location="cpu", weights_only=False)
    if fingerprint(loaded) != fingerprint(value):
        raise ValueError("Full capsule serialization mismatch")
    # Exclusive final object. Never overwrite an earlier generation.
    with path.open("xb") as out, temp.open("rb") as src:
        import shutil
        shutil.copyfileobj(src, out); out.flush(); os.fsync(out.fileno())
    temp.unlink()
    return path


def restore(value, policy, opt, sched, sampler, identity, platform):
    if value["identity"] != identity or value["platform"] != platform:
        raise ValueError("Contract/model/platform changed; use a new migration identity")
    policy.load_state_dict(value["model"], strict=True)
    opt.load_state_dict(value["optimizer"]); sched.load_state_dict(value["scheduler"])
    sampler.restore(value["sampler"]); restore_rng(value["rng"])
    restored = dict(model=policy.state_dict(), optimizer=opt.state_dict(), scheduler=sched.state_dict(),
                    sampler=sampler.state(), rng=rng())
    for k, v in restored.items():
        if fingerprint(v) != fingerprint(value[k]):
            raise ValueError("Restored capsule field differs: " + k)
    return value["step"]

