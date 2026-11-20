"""Run the B-line Colab T4/Drive qualification on one explicitly owned VM."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import time


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[6]
TASK = HERE.parents[4]
RUNTIME = ROOT / ".runtime/ab_b_local_20261110"
RUN = RUNTIME / "near_goal_colab_probe_001"
SCOPE = RUNTIME / "COLAB_PROBE_CONTRACT_001.json"
HOST = ROOT / "scripts/colab_maintenance_20261021/execution/b1_windows_v2"
sys.path[:0] = [str(ROOT), str(HOST), str(TASK / "research/ab_b")]

import drive_relay as relay
import transport
from scripts.colab_maintenance_20261021.runtime import lifecycle_v2 as lifecycle
from scripts.colab_maintenance_20261021.runtime.capture import make_capture, protect
from scripts.colab_maintenance_20261021.runtime.wsl_short_transaction_v1 import ShortTransaction
from scripts.colab_cli_20261020.allocation_intent import read, record
from scripts.colab_cli_20261020.m2_v4.owner_identity import identity


def verify_scope():
    spec = read(SCOPE)
    for name, pin in spec["sources"].items():
        if relay.proof((ROOT / name).read_bytes()) != pin:
            raise ValueError("Qualification source differs")
    if any((path / "STOP").exists() for path in (ROOT, RUNTIME, RUN)):
        raise RuntimeError("Scoped STOP")
    split = RUNTIME / "near_goal_opposite_split_001"
    if list(split.rglob("SAVE_*.json")):
        raise RuntimeError("Reconcile the existing Kaggle comparison before Colab science")
    return spec


def transaction(spec):
    lock = spec["shared_transaction"]
    return ShortTransaction(owner_thread=spec["owner_thread"], task_id=spec["run_id"],
                            module_path=ROOT / lock["public_module_path"],
                            module_sha256=lock["public_module_sha256"], timeout_seconds=35)


def setup():
    from scripts.colab_maintenance_20261021.runtime.windows_account_v1 import load_sdk

    load_sdk()
    from colab_cli.state import StateStore

    private = RUN / "private"
    private.mkdir(exist_ok=True)
    protect(private)
    account = transport.account(ROOT / ".runtime/colab_cli_20261020/private/token.json", allow_post=True)
    store = StateStore(str(private / "sessions.json"))
    return account, store, lifecycle.OfficialProvider(account, store), make_capture(private / "responses")


def closeout(spec, provider, capture):
    if not (RUN / "INTENT.json").exists():
        return dict(status="NO_ASSIGNMENT_REQUEST")
    for path in RUN.glob("release_*/RESULT.json"):
        value = read(path)
        if value["status"] == "RELEASE_CONFIRMED":
            return value
    owner, run_id = spec["owner_thread"], spec["run_id"]
    if not (RUN / "BINDING.json").is_file():
        with transaction(spec) as held:
            outcome = lifecycle.reconcile(RUN, owner, run_id, provider, capture, bind=True,
                                          assert_held=held.assert_held)
        if outcome["status"] != "EXACT_RESPONSE_BOUND":
            return outcome
    return lifecycle.release_exact(RUN, owner, run_id, provider)


def probe(account, session, spec, drive):
    from kernel_entry_v3 import open_runtime

    intent = read(RUN / "INTENT.json")
    stop = intent["requested_epoch"] + spec["lease_seconds"] - spec["closeout_seconds"]
    if stop - time.time() < 250:
        raise TimeoutError("Insufficient qualification time")
    measured = float(account.get_consumption_user_info().consumption_rate_hourly)
    record(RUN / "POST_ASSIGN_RATE.json", dict(account_rate_cu_hour=measured, observed_epoch=time.time()))
    if not 0 <= measured <= spec["maximum_account_rate_cu_hour"]:
        raise ValueError("Account rate outside the qualification envelope")
    remote_access = f"doastra_b_probe_{intent['notebook_uuid']}.access"
    runtime = open_runtime(session, RUN / "private/kernel", print_marker="B_COLAB_PROBE_READY")
    try:
        verify_scope()
        drive._refresh_if_needed()
        if drive.expiry < stop + spec["closeout_seconds"]:
            raise RuntimeError("Access token expires before the frozen lease")
        cfg = dict(spec["input_config"], stop_new_work_epoch=stop)
        # One short-lived access token goes to the newly bound runtime. No refresh fields travel.
        transport.contents(session)._request("PUT", remote_access,
            json_data=dict(name=remote_access, path=remote_access, type="file", format="text", content=drive.access_token))
        source = (HERE / "live_probe_worker.py").read_text(encoding="utf-8")
        code = source + f"\nprint('AB_B_PROBE_RESULT ' + json.dumps(run({cfg!r}, {remote_access!r})))\n"
        remaining = int(stop - time.time())
        if remaining < 45:
            raise TimeoutError("No time for independent byte checks")
        output = runtime.execute_code(code, timeout=min(remaining, 150))
        lines = [line[len("AB_B_PROBE_RESULT "):] for cell in output if cell.get("output_type") == "stream"
                 for line in cell.get("text", "").splitlines() if line.startswith("AB_B_PROBE_RESULT ")]
        if len(lines) != 1 or any(cell.get("output_type") == "error" for cell in output):
            kinds = [cell.get("ename") for cell in output if cell.get("output_type") == "error"]
            record(RUN / "PROBE_UNCONFIRMED.json", dict(error_types=kinds, worker_request_replay=False))
            raise RuntimeError("Cloud qualification result unavailable")
        result = json.loads(lines[0])
        if result["file_id"] != cfg["storage_file_id"] or drive.readback_sha(result["file_id"]) != (result["bytes"], result["sha256"]):
            raise ValueError("Independent Drive readback differs")
        with drive.request("GET", f"{relay.DRIVE}/{result['file_id']}",
                           params={"fields": "id,name,parents,shared,trashed,size"}) as response:
            meta = response.json()
        if (meta["id"], meta["name"], meta["parents"], meta["shared"], meta["trashed"], int(meta["size"])) != (
                result["file_id"], cfg["storage_name"], [cfg["folder_id"]], False, False, result["bytes"]):
            raise ValueError("Independent private folder metadata differs")
        record(RUN / "PROBE_ACCEPTANCE.json", dict(result, storage="FULL_BYTE_SHA256_PASS", native_parity=False))
    finally:
        runtime.stop()


def main(close_only):
    spec = read(SCOPE) if close_only else verify_scope()
    guard = read(RUN / "guard/OWNER.json")
    if lifecycle.process_observation(guard)["status"] != "MATCH":
        raise ValueError("Retained guard identity differs")
    account, store, provider, capture = setup()
    error = None
    try:
        if not close_only:
            drive = relay.drive_session(ROOT)
            relay.probe_folder(drive, spec["input_config"]["folder_id"], spec["folder_name"])
            scope = dict(owner_thread=spec["owner_thread"], run_id=spec["run_id"], alias=spec["alias"],
                         contract_sha256=sha256(SCOPE.read_bytes()).hexdigest(), ticket_sha256=spec["ticket_sha256"],
                         controller=guard, requested=dict(variant="GPU", accelerator="T4", shape=0),
                         user_time_cap="NO_USER_CAP", user_CU_cap="NO_USER_CAP")
            with transaction(spec) as held:
                def admit(_):
                    held.assert_held()
                    snapshot = account.get_consumption_user_info()
                    balance = float(snapshot.paid_compute_units_balance)
                    if balance < spec["cu_reserve"] or time.time() >= spec["latest_start_epoch"]:
                        raise ValueError("Verified allowance or start window unavailable")
                    if account.list_assignments():
                        raise ValueError("Account assignment changed before this bounded probe")
                    record(RUN / "ACCOUNT_ADMISSION.json", dict(paid_balance_cu=balance, observed_epoch=time.time()))
                lifecycle.allocate_once(RUN, scope, provider, capture, admit, assert_held=held.assert_held)
            probe(account, store.get(spec["alias"]), spec, drive)
    except Exception as exc:
        error = dict(type=type(exc).__name__, http_status=getattr(getattr(exc, "response", None), "status_code", None))
    finally:
        try:
            release = closeout(spec, provider, capture)
        except Exception as exc:
            release = dict(status="RELEASE_UNKNOWN", error_type=type(exc).__name__)
        name = "GUARD_CLOSEOUT.json" if close_only else "CONTROLLER_FINAL.json"
        record(RUN / name, dict(error=error, release=release, observed_epoch=time.time()))
    return 0 if error is None and release["status"] in ("RELEASE_CONFIRMED", "NO_ASSIGNMENT_REQUEST") else 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--closeout", action="store_true")
    sys.exit(main(parser.parse_args().closeout))
