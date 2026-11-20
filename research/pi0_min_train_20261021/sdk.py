"""Task-local A100 adapter using the installed official Colab SDK.

Adapted from the existing mainline minimum-loop path; no shared source edits.
"""
from pathlib import Path
import importlib.util
import json
import logging
import os
import sys
import time
import uuid
from .core import read, sha
from scripts.colab_cli_20261020.allocation_intent import record
from scripts.colab_cli_20261020.m2_v4.owner_identity import identity

ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / "plans/pi0_min_train_20261021"
REPORT = ROOT / "reports/pi0_min_train_20261021"
LOCAL = REPORT / "local_assets/cloud_r2"
ALIAS = "pi0-min-train-a100-20261021-r2"
OWNER = "01a15efa-5115-7262-9b5e-9f2796bd831e"


def configure():
    if sys.platform != "linux": raise RuntimeError("Use the existing Ubuntu WSL SDK")
    os.umask(0o077)
    private = LOCAL / "private/sdk"
    private.mkdir(parents=True, exist_ok=True)
    token = private / "token.json"
    if not token.exists():
        with token.open("xb") as out:
            out.write((ROOT / ".runtime/colab_cli_20261020/private/token.json").read_bytes())
    import colab_cli.auth as auth
    import colab_cli.common as common
    from colab_cli.state import SettingsStore, Settings
    from colab_cli.history import HistoryLogger
    auth.TOKEN_CONFIG_PATH = str(token)
    common.state.config_path = str(private / "sessions.json")
    common.state._settings_store = SettingsStore(str(private / "settings.json"))
    if not (private / "settings.json").exists(): common.state._settings_store.save(Settings(enable_update_check=False))
    common.state._history = HistoryLogger(str(private / "history"))
    logging.basicConfig(filename=private / "sdk.log", level=logging.WARNING, force=True)
    return common.state


def grant():
    contract = read(PLAN / "CONTRACT_R2.json")
    ticket = read(PLAN / "PUBLIC_TICKET_R2.json")
    if (ticket["status"] != "PI0_MIN_TRAIN_ADMITTED" or ticket["owner_thread"] != OWNER
            or ticket["contract_sha256"] != sha(PLAN / "CONTRACT_R2.json")
            or ticket["policy_mode"] != "NO_USER_TIME_OR_CU_CAPS_PARALLEL_MINIMAL_LOOPS"
            or ticket["user_CU_cap"] != "NO_USER_CAP" or ticket["user_time_cap"] != "NO_USER_CAP"
            or ticket["accelerator"] != "A100" or ticket["alias"] != ALIAS):
        raise ValueError("Exact new pi0 public admission missing")
    for path, digest in contract["source_files"].items():
        if sha(ROOT / path) != digest: raise ValueError("Frozen pi0 source differs: " + path)
    return contract


def bind(state, intent, value):
    from colab_cli.client import Accelerator, Variant
    from colab_cli.state import SessionState
    matches = [a for a in state.client.list_assignments() if a.endpoint == value.endpoint]
    if len(matches) != 1 or matches[0].accelerator != Accelerator.A100:
        raise ValueError("Exact returned endpoint is not the requested A100")
    if value.endpoint in intent["before_endpoints"]: raise ValueError("Returned endpoint predates this request")
    proxy = value.runtime_proxy_info
    state.store.add(SessionState(name=ALIAS, endpoint=value.endpoint, token=proxy.token, url=proxy.url,
        token_expires_at=proxy.expires_at(), variant=Variant.GPU.value, accelerator=Accelerator.A100.value,
        machine_shape=matches[0].machine_shape.name))
    record(LOCAL / "ALLOCATION.json", dict(intent, endpoint=value.endpoint,
        proxy_credential_expires_at=proxy.expires_at().timestamp(), actual_shape=matches[0].machine_shape.name))


def assign_once(state):
    from colab_cli.client import Accelerator, Variant
    contract = grant()
    owner = read(LOCAL / "OWNER.json")
    if any(owner.get(k) != v for k, v in identity(owner["pid"]).items()):
        raise ValueError("Exact persistent preallocation owner is not alive")
    # Reuse the public short account transaction; it ends before deployment.
    module = ROOT / contract["allocation_transaction_path"]
    if sha(module) != contract["allocation_transaction_sha256"]: raise ValueError("Public transaction source differs")
    spec = importlib.util.spec_from_file_location("pi0_allocation_transaction", module)
    transaction = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(transaction)
    with transaction.allocation_transaction(owner_thread=OWNER, task_id=contract["task_id"]):
        if (LOCAL / "INTENT.json").exists() or state.store.get(ALIAS):
            raise RuntimeError("This attempt already has a request; reconcile the same UUID")
        usage = state.client.get_consumption_user_info()
        if float(usage.paid_compute_units_balance) <= 0: raise RuntimeError("Actual provider balance exhausted")
        inventory = state.client.list_assignments()
        intent = dict(task_id=contract["task_id"], notebook_uuid=str(uuid.uuid4()), alias=ALIAS,
            owner_thread=OWNER, requested_wall=time.time(), accelerator="A100",
            before_endpoints=[a.endpoint for a in inventory], balance_before=str(usage.paid_compute_units_balance),
            contract_sha256=sha(PLAN / "CONTRACT_R2.json"), provider_VM_lease="NOT_EXPOSED_BY_INSTALLED_SDK",
            user_time_cap="NO_USER_CAP", user_CU_cap="NO_USER_CAP")
        record(LOCAL / "INTENT.json", intent)
        value = state.client.assign(uuid.UUID(intent["notebook_uuid"]), variant=Variant.GPU, accelerator=Accelerator.A100, shape=None)
        record(LOCAL / "private/ASSIGNMENT_RETURN.json", value.model_dump(mode="json", by_alias=True))
        bind(state, intent, value)


def main():
    state = configure()
    command = sys.argv[1]
    if command == "allocate": assign_once(state); return
    if command == "reconcile":
        from colab_cli.client import Accelerator, Variant, Assignment
        intent = read(LOCAL / "INTENT.json")
        value = state.client._get_assignment(uuid.UUID(intent["notebook_uuid"]), variant=Variant.GPU, accelerator=Accelerator.A100, shape=None)
        record(LOCAL / "private" / ("GET_" + str(time.time_ns()) + ".json"), value.model_dump(mode="json", by_alias=True))
        if isinstance(value, Assignment) and not (LOCAL / "ALLOCATION.json").exists(): bind(state, intent, value)
        elif isinstance(value, Assignment) and read(LOCAL / "ALLOCATION.json")["endpoint"] != value.endpoint:
            raise ValueError("Same UUID returned a different endpoint")
        return
    allocation = read(LOCAL / "ALLOCATION.json")
    if command == "release":
        intent = read(LOCAL / "INTENT.json")
        if allocation["notebook_uuid"] != intent["notebook_uuid"] or allocation["endpoint"] in intent["before_endpoints"]:
            raise ValueError("Exact release identity differs")
        state.client.unassign(allocation["endpoint"])
        remaining = [a.endpoint for a in state.client.list_assignments()]
        record(LOCAL / "RELEASE.json", dict(status="RELEASE_CONFIRMED" if allocation["endpoint"] not in remaining else "RELEASE_UNKNOWN",
            endpoint=allocation["endpoint"], observed_wall=time.time()))
        return
    session = state.get_session(ALIAS, ignore_missing_session=True)
    if not session or session.endpoint != allocation["endpoint"]: raise ValueError("Owned endpoint/session missing")
    from colab_cli.contents import ContentsClient
    contents = ContentsClient(session)
    if command == "upload": contents.upload(sys.argv[2], sys.argv[3]); return
    if command == "download": contents.download(sys.argv[2], sys.argv[3]); return
    if command == "exec":
        from colab_cli.runtime import ColabRuntime
        runtime = ColabRuntime(session.url, session.token)
        try:
            outputs = runtime.execute_code(Path(sys.argv[2]).read_text(), timeout=None,
                output_hook=lambda output: print(output.get("text", ""), end="", flush=True))
            if any(o.get("output_type") == "error" for o in outputs): raise RuntimeError("Remote pi0 child failed; private output retained")
        finally: runtime.stop()
        return
    raise ValueError("Unsupported own SDK operation")


if __name__ == "__main__": main()
