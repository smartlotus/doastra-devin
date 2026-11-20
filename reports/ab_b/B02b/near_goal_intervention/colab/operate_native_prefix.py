"""Operate one bounded Colab run with independently accepted Drive evidence."""
import argparse
import base64
from hashlib import sha256
import json
from pathlib import Path
import sys
import time
from urllib.parse import parse_qs, urlsplit

import operate_live_probe as probe


ROOT, HERE, RUNTIME = probe.ROOT, probe.HERE, probe.RUNTIME
RUN = RUNTIME / "near_goal_colab_native_prefix_001"
SCOPE = RUN / "COLAB_CONTRACT_001.json"
PACKET = RUN / "NATIVE_PREFIX_PACKET_002.json"
relay, lifecycle, transport, read, record = probe.relay, probe.lifecycle, probe.transport, probe.read, probe.record


def select_attempt(number):
    global RUN, SCOPE, PACKET
    if number not in (1, 2, 3, 4, 5):
        raise ValueError("Unknown native qualification attempt")
    RUN = RUNTIME / f"near_goal_colab_native_prefix_{number:03d}"
    SCOPE = RUN / "COLAB_CONTRACT_001.json"
    PACKET = RUN / "NATIVE_PREFIX_PACKET_002.json"


def select_formal():
    global RUN, SCOPE, PACKET
    from build_formal_packet import RUN_ID

    RUN = RUNTIME / RUN_ID
    SCOPE = RUN / "COLAB_CONTRACT_001.json"
    PACKET = RUN / "FORMAL_PACKET_001.json"


def select_causal():
    global RUN, SCOPE, PACKET
    from build_causal_packet import RUN_ID

    RUN = RUNTIME / RUN_ID
    SCOPE = RUN / "COLAB_CONTRACT_001.json"
    PACKET = RUN / "CAUSAL_PACKET_001.json"


def select_profile():
    global RUN, SCOPE, PACKET
    from build_render_profile import RUN_ID

    RUN = RUNTIME / RUN_ID
    SCOPE = RUN / "COLAB_CONTRACT_001.json"
    PACKET = RUN / "RENDER_PROFILE_PACKET_001.json"


def select_pilot(index, transport_retry=False):
    global RUN, SCOPE, PACKET
    from prepare_conditional_pilot import HOME, ROOT_COUNT

    if type(index) is not int or index not in range(1, ROOT_COUNT+1):
        raise ValueError("Unknown conditional feasibility root")
    RUN = HOME / (f"root_{index:02d}" + ("_transport_02" if transport_retry else ""))
    SCOPE = RUN / "COLAB_CONTRACT_001.json"
    PACKET = RUN / "PILOT_ROOT_PACKET_001.json"


def verify_scope():
    scope = read(SCOPE)
    for relative, pinned in scope["sources"].items():
        if relay.proof((ROOT / relative).read_bytes()) != pinned:
            raise ValueError("Native qualification source differs")
    if any((path / "STOP").exists() for path in (ROOT, RUNTIME, RUN)):
        raise RuntimeError("Scoped STOP")
    if list((RUNTIME / "near_goal_opposite_split_001").rglob("SAVE_*.json")):
        raise RuntimeError("A Kaggle dispatch requires reconciliation")
    if scope["status"] == "COLAB_REFLECTED_FORMAL_FROZEN":
        early = RUNTIME / "near_goal_colab_native_prefix_005"
        if (read(early / "INDEPENDENT_AUDIT.json")["status"] != "COLAB_PREFIX_EVIDENCE_AUDITED"
                or read(early / "CONTROLLER_FINAL.json")["release"]["status"] != "RELEASE_CONFIRMED"):
            raise ValueError("The exact Colab qualification has not been closed")
    if scope["status"] == "COLAB_CAUSAL_PREFIX_FROZEN":
        earlier = RUNTIME / "near_goal_colab_reflected_formal_001"
        if read(earlier / "INDEPENDENT_AUDIT.json")["status"] != "ALL_THREE_REFLECTED_CASES_AUDITED":
            raise ValueError("The formal reflected comparison has not been audited")
    if scope["status"] == "COLAB_RENDER_PROFILE_FROZEN":
        causal = RUNTIME / "near_goal_colab_causal_prefix_001"
        if read(causal / "INDEPENDENT_AUDIT.json")["status"] != "CAUSAL_PREFIX_INDEPENDENTLY_VERIFIED":
            raise ValueError("Opened causal replay qualification is missing")
    if scope["status"] == "COLAB_CONDITIONAL_ROOT_FROZEN":
        plan = read(RUN.parent / "PILOT_PLAN_001.json")
        if plan["status"] != "CONDITIONAL_FEASIBILITY_FROZEN_BEFORE_OUTCOMES" or (RUN.parent / "STOP").exists():
            raise ValueError("Conditional feasibility batch is unavailable")
    return scope


class SignedURL(Exception):
    """Internal transfer of a short-lived provider result, without formatting it."""


def dataset_url(ref):
    from research.kaggle_adapter_20261024.account import authenticated_api
    from kagglesdk.datasets.types.dataset_api_service import ApiDownloadDatasetRequest

    owner, name, version = ref.split("/")
    request = ApiDownloadDatasetRequest()
    request.owner_slug, request.dataset_slug, request.dataset_version_number = owner, name, int(version)
    try:
        with authenticated_api().build_kaggle_client() as client:
            http = client.http_client()
            session = http._session
            endpoint = http._get_request_url("datasets.DatasetApiService", "DownloadDataset")
            send = session.send

            def redirect(prepared, **kwargs):
                if prepared.method != "POST" or prepared.url != endpoint or http._verbose:
                    raise ValueError("Unexpected request for original dataset")
                kwargs.update(allow_redirects=False, timeout=(10, 20))
                with send(prepared, **kwargs) as response:
                    url = response.headers.get("Location", "")
                    parsed = urlsplit(url)
                    if (response.status_code != 302 or (parsed.scheme, parsed.hostname) != ("https", "storage.googleapis.com")
                            or parsed.port not in (None, 443) or parsed.username is not None or parsed.password is not None):
                        raise ValueError("Exact dataset did not return a bound GCS object")
                    if "X-Goog-Signature" not in parse_qs(parsed.query):
                        raise ValueError("Expected time-limited dataset read URL")
                    raise SignedURL(url)
            session.send = redirect
            try:
                client.datasets.dataset_api_client.download_dataset(request)
            finally:
                session.send = send
    except SignedURL as found:
        return found.args[0]
    raise RuntimeError("Exact version download route was not returned")


def setup():
    from scripts.colab_maintenance_20261021.runtime.windows_account_v1 import load_sdk
    from scripts.colab_maintenance_20261021.runtime.capture import protect, make_capture

    load_sdk()
    from colab_cli.state import StateStore

    private = RUN / "private"
    private.mkdir(exist_ok=True)
    protect(private)
    account = transport.account(ROOT / ".runtime/colab_cli_20261020/private/token.json", allow_post=True)
    store = StateStore(str(private / "sessions.json"))
    return account, store, lifecycle.OfficialProvider(account, store), make_capture(private / "responses")


def release(scope, provider, capture):
    if not (RUN / "INTENT.json").exists():
        return dict(status="NO_ASSIGNMENT_REQUEST")
    for item in RUN.glob("release_*/RESULT.json"):
        evidence = read(item)
        if evidence["status"] == "RELEASE_CONFIRMED":
            return evidence
    if not (RUN / "BINDING.json").exists():
        with probe.transaction(scope) as held:
            observed = lifecycle.reconcile(RUN, scope["owner_thread"], scope["run_id"], provider, capture,
                                           bind=True, assert_held=held.assert_held)
        if observed["status"] != "EXACT_RESPONSE_BOUND":
            return observed
    return lifecycle.release_exact(RUN, scope["owner_thread"], scope["run_id"], provider)


def stage_files(runtime, content, scope, stop_epoch, access):
    sandbox = scope["run_id"]
    deployed = {name: (HERE / name).read_bytes() for name in ("native_assets.py", "qualify_native.py", "native_prefix_entry.py")}
    if scope["status"] == "COLAB_CONDITIONAL_ROOT_FROZEN":
        deployed["pilot_archive_access.py"] = (HERE / "pilot_archive_access.py").read_bytes()
    deployed["PACKET.json"] = PACKET.read_bytes()
    deployed["CONFIG.json"] = json.dumps(dict(scope["worker_config"], stop_new_work_epoch=stop_epoch)).encode()
    deployed["SOURCE_ACCESS.once.json"] = json.dumps(access).encode()
    staged = {}
    fragments = {}
    if scope["status"] == "COLAB_CONDITIONAL_ROOT_FROZEN":
        packet = deployed.pop("PACKET.json")
        names = []
        for offset in range(0, len(packet), 48*1024):
            name = f"packet_part_{len(names):02d}"
            names.append(name)
            deployed[name] = base64.b64encode(packet[offset:offset+48*1024])
        fragments["PACKET.json"] = [names, sha256(packet).hexdigest()]
    for name, data in deployed.items():
        target = f"{sandbox}__{name}"
        try:
            content._request("PUT", target, json_data=dict(name=target, path=target, type="file",
                                                            format="text", content=data.decode("utf-8")))
        except RuntimeError as error:
            record(RUN / "STAGE_FAILURE.json", dict(phase="CONTENTS_PUT", file=name, error_type=type(error).__name__))
            raise
        staged[name] = [target, sha256(data).hexdigest()]
    # The kernel moves the exact files from its working root into the private job folder.
    code = ("from pathlib import Path\nfrom hashlib import sha256\nfrom base64 import b64decode\n"
            f"area=Path('/content/{sandbox}')\narea.mkdir(mode=0o700)\n"
            f"for name,(source,digest) in {staged!r}.items():\n"
            "    path=Path(source)\n"
            "    if sha256(path.read_bytes()).hexdigest()!=digest: raise ValueError('Staged file bytes differ')\n"
            "    path.rename(area/name)\n"
            f"for name,(parts,digest) in {fragments!r}.items():\n"
            "    body=b''.join(b64decode((area/part).read_bytes(),validate=True) for part in parts)\n"
            "    if sha256(body).hexdigest()!=digest: raise ValueError('Reassembled packet differs')\n"
            "    with (area/name).open('xb') as file: file.write(body)\n"
            "    for part in parts: (area/part).unlink()\n"
            "print('B_NATIVE_STAGE_READY')\n")
    output = runtime.execute_code(code, timeout=35)
    if any(row.get("output_type") == "error" for row in output) or not any("B_NATIVE_STAGE_READY" in row.get("text", "") for row in output):
        kinds = [row.get("ename") for row in output if row.get("output_type") == "error"]
        record(RUN / "STAGE_FAILURE.json", dict(phase="KERNEL_FILE_VERIFICATION", error_types=kinds))
        raise RuntimeError("Native qualification files not verified by the owning runtime")
    record(RUN / "STAGE_VERIFIED.json", dict(files=list(staged), reassembled_files=list(fragments),
                                             exact_bytes_verified=True))
    return sandbox


def collect(content, drive, scope, sandbox, observe_until, renewal=None):
    storage = scope["worker_config"]["storage"]
    pause = 10
    while time.time() < observe_until:
        verify_scope()
        try:
            response = content._request("GET", sandbox + "/FINAL.json", params={"content": "1"})
        except (FileNotFoundError, RuntimeError):
            if renewal is not None:
                from pilot_archive_access import deliver_if_due

                lease_end, renew_at = renewal
                deliver_if_due(content, drive, RUN, dict(scope, lease_end_epoch=lease_end), renew_at)
            time.sleep(min(pause, max(0, observe_until-time.time())))
            pause = min(30, pause + 5)
            continue
        raw = response["content"]
        if response["format"] == "base64":
            raw = base64.b64decode(raw, validate=True).decode()
        if len(raw) > 64 * 1024:
            raise ValueError("Unbounded compact qualification evidence")
        final = json.loads(raw)
        archive = final["archive"]
        record(RUN / "CLOUD_FINAL.json", final)
        if "sha256" not in archive:
            raise RuntimeError("No qualification archive was committed")
        if archive["file_id"] != storage["id"] or not 0 < archive["bytes"] <= scope["worker_config"]["output_cap_bytes"]:
            raise ValueError("Invalid native archive identity")
        if drive.readback_sha(storage["id"]) != (archive["bytes"], archive["sha256"]):
            raise ValueError("Native archive provider readback differs")
        with drive.request("GET", f"{relay.DRIVE}/{storage['id']}", params={"fields": "id,name,parents,size,shared,trashed"}) as response:
            meta = response.json()
        if (meta["id"], meta["name"], meta["parents"], int(meta["size"]), meta["shared"], meta["trashed"]) != (
                storage["id"], storage["name"], [storage["folder_id"]], archive["bytes"], False, False):
            raise ValueError("Native qualification archive location differs")
        record(RUN / "ARCHIVE_ACCEPTANCE.json", dict(final, provider_readback="FULL_BYTE_SHA256_PASS"))
        return
    raise TimeoutError("Native qualification terminal unconfirmed by its release window")


def execute(scope, account, store, drive, access):
    from kernel_entry_v3 import open_runtime

    intent = read(RUN / "INTENT.json")
    lease_end = intent["requested_epoch"] + scope["lease_seconds"]
    stop = lease_end - scope["closeout_seconds"]
    pilot = scope["status"] == "COLAB_CONDITIONAL_ROOT_FROZEN"
    renewal = None
    if pilot:
        from pilot_archive_access import plan

        renewal = (lease_end, plan(drive.expiry, lease_end, time.time()))
    usage = account.get_consumption_user_info()
    if not 0 < float(usage.consumption_rate_hourly) <= scope["maximum_account_rate_cu_hour"]:
        raise ValueError("Native qualification exceeds the scoped account rate")
    if (not pilot and drive.expiry < lease_end) or stop - time.time() < 1400:
        raise TimeoutError("Connection lifetime or processing budget below initial admission")
    session = store.get(scope["alias"])
    content = transport.contents(session)
    runtime = open_runtime(session, RUN / "private/kernel", print_marker="B_COLAB_NATIVE_READY")
    try:
        sandbox = stage_files(runtime, content, scope, stop, access)
        if stop - time.time() < 1300:
            raise TimeoutError("Too little remaining time for original environment setup")
        record(RUN / "WORKER_OPENED.json", dict(contract_id=scope["worker_config"]["contract_id"], run_id=sandbox,
                                                processing_stop_epoch=stop, automatic_replay=False))
        folder = "/content/" + sandbox
        command = ("import subprocess,sys\nfrom pathlib import Path\n"
                   f"root=Path({folder!r})\n"
                   "with (root/'worker.log').open('xb') as log:\n"
                   "    child=subprocess.Popen([sys.executable,'-B',str(root/'native_prefix_entry.py'),str(root)],"
                   "stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)\n"
                   "print('B_NATIVE_PID',child.pid)\n")
        output = runtime.execute_code(command, timeout=30)
        lines = [line for row in output if row.get("output_type") == "stream"
                 for line in row.get("text", "").splitlines() if line.startswith("B_NATIVE_PID ")]
        if len(lines) == 1 and lines[0].split()[-1].isdigit():
            record(RUN / "WORKER_PID.json", dict(pid=int(lines[0].split()[-1]), endpoint=session.endpoint))
        collect(content, drive, scope, "content/" + sandbox, stop + (140 if pilot else 80), renewal)
    finally:
        runtime.stop()


def main(close_only):
    scope = read(SCOPE) if close_only else verify_scope()
    guard = read(RUN / "guard/OWNER.json")
    if lifecycle.process_observation(guard)["status"] != "MATCH":
        raise ValueError("Exact local retained guard missing")
    account, store, provider, capture = setup()
    error = None
    try:
        if not close_only:
            from concurrent.futures import ThreadPoolExecutor

            sys.path.append(str(ROOT / ".runtime/kaggle_adapter_20261024/venv/Lib/site-packages"))
            sources = scope["worker_config"]["datasets"]
            with ThreadPoolExecutor(max_workers=2) as pool:
                urls = list(pool.map(dataset_url, [item["ref"] for item in sources]))
            drive = relay.drive_session(ROOT)
            relay.probe_folder(drive, scope["worker_config"]["storage"]["folder_id"], "doastra-ab-b-20261110")
            if drive.expiry - time.time() < scope["lease_seconds"] + 150:
                drive.access_token = ""
            drive._refresh_if_needed()
            record(RUN / "ACCESS_WINDOW.json", dict(remaining_seconds=drive.expiry-time.time(),
                                                     lease_seconds=scope["lease_seconds"], refresh_material_sent=False))
            access = dict(drive_access=drive.access_token, drive_access_expiry=drive.expiry,
                          dataset_sources={item["label"]: url for item, url in zip(sources, urls, strict=True)})
            owner_scope = dict(owner_thread=scope["owner_thread"], run_id=scope["run_id"], alias=scope["alias"],
                               contract_sha256=sha256(SCOPE.read_bytes()).hexdigest(), ticket_sha256=scope["ticket_sha256"],
                               controller=guard, requested=dict(variant="GPU", accelerator="T4", shape=0),
                               user_time_cap="NO_USER_CAP", user_CU_cap="NO_USER_CAP")
            with probe.transaction(scope) as held:
                def admit(_):
                    held.assert_held()
                    verify_scope()
                    now = time.time()
                    if scope["status"] == "COLAB_CONDITIONAL_ROOT_FROZEN":
                        from pilot_archive_access import plan

                        plan(drive.expiry, now + scope["lease_seconds"], now)
                        expiry_ok = drive.expiry > now + 1200
                    else:
                        expiry_ok = drive.expiry >= now + scope["lease_seconds"]
                    if now >= scope["latest_start_epoch"] or not expiry_ok:
                        raise TimeoutError("Original provider or access window insufficient")
                    usage = account.get_consumption_user_info()
                    if float(usage.paid_compute_units_balance) < scope["cu_reserve"] or account.list_assignments():
                        raise ValueError("Observed Colab resources differ from the frozen admission")
                    record(RUN / "ACCOUNT_ADMISSION.json", dict(balance_cu=float(usage.paid_compute_units_balance), epoch=time.time()))
                lifecycle.allocate_once(RUN, owner_scope, provider, capture, admit, assert_held=held.assert_held)
            execute(scope, account, store, drive, access)
    except Exception as exc:
        error = dict(type=type(exc).__name__, http_status=getattr(getattr(exc, "response", None), "status_code", None))
    finally:
        try:
            released = release(scope, provider, capture)
        except Exception as exc:
            released = dict(status="RELEASE_UNKNOWN", error_type=type(exc).__name__)
        record(RUN / ("GUARD_CLOSEOUT.json" if close_only else "CONTROLLER_FINAL.json"),
               dict(error=error, release=released, epoch=time.time()))
    return 0 if error is None and released["status"] in ("RELEASE_CONFIRMED", "NO_ASSIGNMENT_REQUEST") else 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--closeout", action="store_true")
    parser.add_argument("--pilot-transport-retry", action="store_true")
    job = parser.add_mutually_exclusive_group()
    job.add_argument("--attempt", type=int, choices=(1, 2, 3, 4, 5), default=1)
    job.add_argument("--formal", action="store_true")
    job.add_argument("--causal", action="store_true")
    job.add_argument("--render-profile", action="store_true")
    job.add_argument("--pilot-root", type=int, choices=range(1, 9))
    args = parser.parse_args()
    if args.formal:
        select_formal()
    elif args.causal:
        select_causal()
    elif args.render_profile:
        select_profile()
    elif args.pilot_root is not None:
        select_pilot(args.pilot_root, args.pilot_transport_retry)
    else:
        select_attempt(args.attempt)
    sys.exit(main(args.closeout))
