"""Official Colab CLI adapter for this task's already existing T4 only."""
from pathlib import Path
import json
import logging
import os
import shutil
import sys
import base64
import signal
import time

BASE = Path(__file__).resolve().parents[1]
PROJECT = next(p for p in BASE.parents if (p/".git").exists())
PRIVATE = BASE/".runtime_cli/private"
SESSION = "doastra-r2-b1-cubeplace-t4-20261020"
ENDPOINT = "gpu-t4-s-kkb-ass1a1-33vskq9dz5vln"


def configure():
    if sys.platform != "linux":
        raise SystemExit("Run this adapter through the installed Ubuntu WSL CLI Python.")
    os.umask(0o077)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    token = PRIVATE/"token.json"
    if not token.exists():
        # Reuse the user's completed OAuth without displaying credentials or
        # changing the other executor's session/configuration/history files.
        original = PROJECT/".runtime/colab_cli_20261020/private/token.json"
        if not original.is_file():
            raise FileNotFoundError("Completed project OAuth credentials are unavailable")
        raw = original.read_bytes()
        json.loads(raw)
        with token.open("xb") as out:
            out.write(raw)
    import colab_cli.auth as auth
    import colab_cli.common as common
    from colab_cli.history import HistoryLogger
    from colab_cli.state import SettingsStore, Settings
    auth.TOKEN_CONFIG_PATH = str(token)
    common.state.config_path = str(PRIVATE/"sessions.json")
    common.state._settings_store = SettingsStore(str(PRIVATE/"settings.json"))
    if not (PRIVATE/"settings.json").exists():
        common.state._settings_store.save(Settings(enable_update_check=False))
    common.state._history = HistoryLogger(str(PRIVATE/"history"))
    logging.basicConfig(level=logging.WARNING, filename=PRIVATE/"client.log", force=True)
    return common.state


def attach(state):
    from colab_cli.state import SessionState
    assignments = state.client.list_assignments()
    matches = [a for a in assignments if a.endpoint == ENDPOINT]
    if len(matches) != 1 or matches[0].accelerator.value != "T4":
        raise RuntimeError("The user's exact existing T4 assignment is no longer present; do not allocate a replacement.")
    a = matches[0]
    existing = state.store.get(SESSION)
    old_alias = "doastra-round2-existing-t4-20261020"
    previous_alias = state.store.get(old_alias)
    if existing is None and previous_alias is not None and previous_alias.endpoint == ENDPOINT:
        existing = previous_alias
    if existing and existing.endpoint != ENDPOINT:
        raise RuntimeError("Existing local alias is bound to a different VM")
    s = SessionState(name=SESSION, token=a.runtime_proxy_info.token, url=a.runtime_proxy_info.url,
                     endpoint=a.endpoint, token_expires_at=a.runtime_proxy_info.expires_at(),
                     variant="GPU", accelerator="T4", machine_shape=a.machine_shape.name,
                     kernel_id=existing.kernel_id if existing else None,
                     session_id=existing.session_id if existing else None)
    state.store.add(s)
    if previous_alias is not None and previous_alias.endpoint == ENDPOINT:
        state.store.remove(old_alias)
    receipt = dict(status="ATTACHED_EXISTING_T4_NO_NEW_ALLOCATION", session=SESSION,
                   endpoint=ENDPOINT, accelerator="T4", other_assignments_controlled=False)
    (BASE/"observations/CLI_T4_ATTACHMENT.json").write_text(json.dumps(receipt, indent=2)+"\n")
    print(json.dumps(receipt))


def check_scope(arguments):
    if not arguments:
        raise SystemExit("Specify attach, sessions, usage, or an explicit named-session command")
    if arguments[0] in ("attach", "sessions", "usage", "version", "release-completed-training"):
        if len(arguments) != 1:
            raise SystemExit("Inventory/attach commands take no additional arguments")
        return
    if arguments[0] == "upload-large":
        if len(arguments) != 3:
            raise SystemExit("upload-large takes an explicit local file and a task-owned incoming path")
        source = Path(arguments[1]).resolve()
        source.relative_to(BASE)
        remote = arguments[2]
        if not remote.startswith("/content/doastra_round2/incoming/") or ".." in Path(remote).parts:
            raise SystemExit("Large uploads are confined to this task's incoming directory")
        return
    if arguments[0] not in ("status", "exec", "upload", "download", "ls"):
        raise SystemExit("This adapter attaches to the existing VM; it cannot create, restart, stop or remove runtimes/files")
    aliases = [arguments[i+1] for i, arg in enumerate(arguments[:-1]) if arg in ("-s", "--session")]
    if aliases != [SESSION]:
        raise SystemExit("Specify exactly -s "+SESSION)


def release_completed_training(state):
    """Release only this exact VM after completed, verified Drive closeout."""
    from datetime import datetime,timezone
    from colab_cli.contents import ContentsClient
    from monitor import get_json
    session=state.get_session(SESSION)
    if session.endpoint!=ENDPOINT:raise RuntimeError("Wrong release target")
    client=ContentsClient(session)
    owner=get_json(client,"/content/doastra_round2/RUNTIME_OWNER.json")
    final=get_json(client,"/content/doastra_round2/B1_FINALIZATION.json")
    if owner.get("owner_chat")!="01a158e1-23f9-7570-80d0-b95fceef8c86" or owner.get("endpoint")!=ENDPOINT:
        raise RuntimeError("Runtime belongs to another owner")
    if final.get("release_allowed") is not True or final["summary"]["actual_optimizer_updates"]!=10000:
        raise RuntimeError("Final training evidence not ready; do not release")
    if owner.get("current_run")!=final["summary"]["run"]:
        raise RuntimeError("Runtime has moved to a different run")
    for path in ("/content/doastra_round2/GPU_TRAIN_OWNER.json",final["summary"]["run"]+"/OWNER.json"):
        try:client._request("GET",path,params={"content":"0"})
        except FileNotFoundError:pass
        else:raise RuntimeError("Worker owner still exists; do not release")
    receipt=dict(status="RELEASE_REQUESTED",endpoint=ENDPOINT,session=SESSION,
        observed_at_utc=datetime.now(timezone.utc).isoformat(),training_run=final["summary"]["run"],
        finalization_sha256=__import__("hashlib").sha256(json.dumps(final,sort_keys=True).encode()).hexdigest(),
        checkpoint_durability=final["summary"]["durability_level"],
        reason="Fixed training and immediate inference export finished; verified Drive closeout before release",other_endpoints_controlled=False)
    path=BASE/"observations/CLI_T4_RELEASE.json"
    path.write_text(json.dumps(receipt,indent=2)+"\n")
    try:
        state.client.unassign(ENDPOINT)
        for attempt in range(3):
            endpoints=[a.endpoint for a in state.client.list_assignments()]
            if ENDPOINT not in endpoints:
                state.store.remove(SESSION)
                receipt.update(status="RELEASED_CONFIRMED_BY_SERVER_ASSIGNMENT_INVENTORY",remaining_endpoints=endpoints,
                               verified_at_utc=datetime.now(timezone.utc).isoformat())
                break
            time.sleep(3)
        else:receipt["status"]="RELEASE_UNKNOWN_ENDPOINT_STILL_LISTED"
    except Exception as exc:
        receipt.update(status="RELEASE_UNKNOWN",error_type=type(exc).__name__)
    path.write_text(json.dumps(receipt,indent=2)+"\n")
    print(json.dumps(receipt,indent=2))
    if receipt["status"]!="RELEASED_CONFIRMED_BY_SERVER_ASSIGNMENT_INVENTORY":
        raise SystemExit("Release not confirmed; recheck exact endpoint, do not allocate a replacement")


def upload_large(state, source, destination):
    """Bounded Jupyter chunk upload using the installed official client's transport."""
    from colab_cli.contents import ContentsClient
    source = Path(source)
    if not source.is_file() or source.stat().st_size > 512*1024**2:
        raise ValueError("Explicit regular file of at most512MiB required")
    session = state.get_session(SESSION)
    if session.endpoint != ENDPOINT:
        raise RuntimeError("Wrong runtime assignment")
    client = ContentsClient(session)
    def timeout(signum, frame):
        raise TimeoutError("Upload chunk timeout; preserve the partial remote file")
    previous = signal.signal(signal.SIGALRM, timeout)
    started = time.monotonic()
    try:
        signal.alarm(60)
        try:
            client._request("GET", destination, params={"content":"0"})
        except FileNotFoundError:
            pass
        else:
            raise FileExistsError("Remote target exists; inspect instead of overwriting")
        finally:
            signal.alarm(0)
        total=source.stat().st_size
        sent=0; index=1
        with source.open("rb") as f:
            while sent < total:
                if time.monotonic()-started > 600:
                    raise TimeoutError("600s transfer cap; no automatic retry")
                block=f.read(2*1024**2)
                final=sent+len(block)==total
                payload=dict(name=Path(destination).name,path=destination,type="file",format="base64",
                             content=base64.b64encode(block).decode("ascii"),chunk=-1 if final else index)
                signal.alarm(60)
                client._request("PUT",destination,json_data=payload)
                signal.alarm(0)
                sent+=len(block);index+=1
                print(json.dumps(dict(event="UPLOAD_PROGRESS",bytes=sent,total=total)),flush=True)
        signal.alarm(60)
        info=client._request("GET",destination,params={"content":"0"})
        signal.alarm(0)
        if info.get("size")!=total:
            raise ValueError("Remote upload size mismatch; preserve file for diagnosis")
        print(json.dumps(dict(status="UPLOAD_COMPLETE_REMOTE_HASH_PENDING",bytes=total,
                              remote=destination,elapsed_s=time.monotonic()-started)),flush=True)
    except Exception as exc:
        import requests
        if isinstance(exc,requests.RequestException):
            code=getattr(getattr(exc,"response",None),"status_code",None)
            raise RuntimeError("Official CLI transfer transport error: "+type(exc).__name__+" status="+str(code)) from None
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM,previous)


def main():
    args = sys.argv[1:]
    check_scope(args)
    state = configure()
    if args[0] == "attach":
        attach(state)
        return
    if args[0]=="release-completed-training":
        release_completed_training(state)
        return
    if args[0] == "upload-large":
        upload_large(state,args[1],args[2])
        return
    if args[0] not in ("sessions", "usage", "version"):
        session = state.get_session(SESSION)
        if session.endpoint != ENDPOINT:
            raise RuntimeError("Wrong runtime assignment")
        if args[0]=="exec":
            # Distinct websocket client identity; keep the same remote kernel.
            # Reusing a persisted Jupyter session id lets a stale local client's
            # websocket displace the next CLI connection.
            session.session_id=None
            state.store.add(session)
    history = PRIVATE/"history"/(SESSION+".jsonl")
    offset = history.stat().st_size if history.exists() else 0
    import colab_cli.cli as upstream
    upstream.setup_logging = lambda *a, **kw: None
    sys.argv = ["colab", "--auth=oauth2", "--config", str(PRIVATE/"sessions.json"), *args]
    try:
        upstream.main()
    except SystemExit as exc:
        if exc.code not in (0, None):
            raise
    if args[0] == "exec" and history.exists():
        with history.open("rb") as f:
            f.seek(offset)
            for line in f:
                record = json.loads(line)
                if any(o.get("output_type") == "error" for o in record.get("outputs", [])):
                    raise SystemExit("Remote execution returned an error; preserve the displayed traceback and inspect the same VM")


if __name__ == "__main__":
    main()
