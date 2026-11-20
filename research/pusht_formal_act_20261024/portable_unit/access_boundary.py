"""Reuse the existing confirmed exchange at complete compute/object boundaries."""
from contextlib import contextmanager
import importlib.util
import os
from pathlib import Path
import sys
from .manifest import atomic, read, sha


class ScopedStop(RuntimeError):
    pass


def restore_sequence(boundary):
    """A new child may continue only the same fully closed exchange."""
    path = boundary.base / "ACCESS_REQUEST.json"
    if not path.exists():
        if any(boundary.base.glob("OFFER_boundary_*.json")):
            raise ValueError("Exchange evidence exists without its original request")
        return
    request = read(path)
    rid = request.get("request_id", "")
    if not rid.startswith("boundary_") or not rid[9:].isdigit():
        raise ValueError("Invalid previous exchange sequence")
    selected = read(boundary.base / ("SELECTED_" + rid + ".json"))
    ready = read(boundary.base / ("READY_" + rid + ".json"))
    access = read(boundary.access)
    for value in (request, selected, ready):
        if value.get("request_id") != rid or any(value.get(k) != v for k, v in boundary.context.items()):
            raise ValueError("Previous exchange belongs to another job")
    if selected.get("status") != "SELECTED_AFTER_CONFIRM":
        raise ValueError("Previous exchange never selected a confirmed generation")
    for value in (selected, ready):
        if value.get("sha256") != sha(boundary.access) or value.get("expires_at_epoch") != access["expires_at_epoch"]:
            raise ValueError("Previous exchange is incomplete or active generation differs")
    boundary.sequence = int(rid[9:])


@contextmanager
def complete_unit(boundary, *, closeout=False):
    if boundary is None:
        yield
        return
    prior = getattr(boundary, 'closeout_only', False)
    boundary.closeout_only = closeout
    try:
        if not closeout and getattr(boundary, 'base', None) is not None and (boundary.base / 'STOP').exists():
            raise ScopedStop('STOP before a new complete unit')
        boundary.ensure()
        if not closeout and getattr(boundary, 'base', None) is not None and (boundary.base / 'STOP').exists():
            raise ScopedStop('STOP after a closed credential exchange')
        if boundary.inflight:
            raise ValueError("Nested compute/provider work is not a closed boundary")
        boundary.inflight = True
        try:
            yield
        finally:
            boundary.inflight = False
    finally:
        boundary.closeout_only = prior


def update(boundary, function, *args):
    if boundary is not None and (boundary.base / "STOP").exists():
        raise ScopedStop("Scoped STOP before next optimizer update")
    with complete_unit(boundary):
        # Never rotate credentials inside the four-microbatch vendor update.
        if boundary is not None and (boundary.base / "STOP").exists():
            raise ScopedStop("Scoped STOP during credential preparation")
        return function(*args)


def from_manifest(root, manifest):
    binding = manifest["runtime"]["access_exchange"]
    directory = Path(root) / binding["module_directory"]
    for name, expected in binding["source_sha256"].items():
        if sha(directory / name) != expected:
            raise ValueError("Existing credential exchange source differs")
    base_value = os.environ.get("DOASTRA_EXCHANGE_BASE")
    if not base_value:
        raise ValueError("Explicit confirmed-exchange base required")
    base = Path(base_value).resolve()
    if Path(os.environ["DOASTRA_ACCESS_FILE"]).resolve() != base / "private/access.json":
        raise ValueError("Host and worker must share the explicit access projection")
    config = read(base / "JOB_CONFIG.json")
    context = {k: config[k] for k in ("task_id", "endpoint", "notebook_uuid", "source_packet_sha256")}
    if context["endpoint"] != os.environ["DOASTRA_PROVIDER_ENDPOINT"]:
        raise ValueError("Exchange endpoint differs from actual assigned endpoint")
    # Original boundary.py imports its sibling download.py in standalone mode.
    sys.path.insert(0, str(directory))
    try:
        spec = importlib.util.spec_from_file_location("formal_existing_boundary", directory / "boundary.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(directory))
    from .provider_persistence import Publisher
    raw = Publisher.from_manifest(root, manifest)
    def probe(slot, request_id):
        path = base / (request_id + "_probe.json")
        atomic(path, dict(context, request_id=request_id))
        # Raw Store is intentional: the exchange must not recursively renew itself.
        raw.store.bind_namespace(raw.namespace, "mainline")
        return raw.store.put(path, "mainline", "act-access-" + context["notebook_uuid"].replace("-", "") + "-" + request_id, sha(path), 4096)
    boundary = module.WorkerBoundary(base, context, probe)
    restore_sequence(boundary)
    return boundary
