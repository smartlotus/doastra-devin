"""One bounded account observation using existing SDK, account and TLS route.

No VM control calls. An expired original grant can be refreshed once into a
protected task-local snapshot; the original credential file is never changed.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "reports/single_chat_execution_20261024"


def observe(label):
    from google.oauth2.credentials import Credentials
    from google.auth.transport.requests import Request
    from scripts.colab_maintenance_20261021.runtime.capture import protect
    from scripts.colab_maintenance_20261021.runtime.windows_account_v1 import readonly_snapshot
    from research.pusht_dataset192_export_fix_20261023 import transport_put_v4 as transport
    from research.pusht_dataset192_mainline_recovery_v7_20261023.route import FrozenRoute

    if not label or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789_-" for c in label):
        raise ValueError("Explicit portable observation label required")
    receipt = REPORT / (label + ".json")
    if receipt.exists():
        raise FileExistsError("Observation is immutable; inspect it before any new call")
    private = REPORT / ".private" / label
    private.mkdir(parents=True, exist_ok=False)
    protect(private)
    source = ROOT / ".runtime/colab_cli_20261020/private/token.json"
    original = source.read_bytes()
    info = json.loads(original)
    if info.get("token_uri") != "https://oauth2.googleapis.com/token":
        raise ValueError("Original SDK OAuth endpoint required")
    result = dict(status="NOT_CONFIRMED", observed_at=datetime.now().astimezone().isoformat(),
                  owner_chat="01a1697a-601b-7c50-bc59-0cda4d940adf",
                  source_sha256=hashlib.sha256(original).hexdigest(),
                  SDK_refresh_POSTs=0, account_GETs_attempted=0, VM_control_calls=0,
                  original_source_written=False, implicit_refresh_attempts=0,
                  provider_lease="NOT_EXPOSED_BY_INSTALLED_SDK")
    session = client = None
    try:
        route = FrozenRoute(transport, lambda *a, **k: None)
        result["route"] = route.receipt()
        credentials = Credentials.from_authorized_user_info(info)
        expiry = credentials.expiry
        expiry = expiry.replace(tzinfo=timezone.utc) if expiry.tzinfo is None else expiry
        if not credentials.valid or expiry.timestamp() <= time.time() + 300:
            session = route.session()
            request = Request(session=session)

            def once(*args, **kwargs):
                route.check()
                url = kwargs.get("url", args[0] if args else "")
                method = kwargs.get("method", args[1] if len(args) > 1 else "")
                if (url != info["token_uri"] or method.upper() != "POST"
                        or result["SDK_refresh_POSTs"]):
                    raise ValueError("Only one explicit SDK refresh allowed")
                result["SDK_refresh_POSTs"] += 1
                response = request(*args, **kwargs)
                result["SDK_refresh_HTTP_status"] = response.status
                return response

            credentials.refresh(once)
        snapshot = json.loads(credentials.to_json())
        if any(snapshot.get(k) != info.get(k) for k in
               ("client_id", "client_secret", "refresh_token", "scopes", "token_uri")):
            raise ValueError("Original SDK account/scopes changed")
        target = private / "authorized_user.json"
        raw = (json.dumps(snapshot, indent=2) + "\n").encode()
        with target.open("xb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        protect(private, verify=True)
        if target.read_bytes() != raw or source.read_bytes() != original:
            raise ValueError("Source or snapshot readback differs")
        client = transport.account(target, allow_post=False)
        auth = client.session.session
        previous = auth._auth_request

        class RefuseRefresh:
            session = previous.session

            def __call__(self, *args, **kwargs):
                result["implicit_refresh_attempts"] += 1
                raise RuntimeError("No implicit refresh in observation")

        auth._auth_request = RefuseRefresh()
        original_request = client.session.request

        def counted(method, url, **kwargs):
            route.check()
            if method.upper() != "GET":
                raise ValueError("Account observation is GET only")
            result["account_GETs_attempted"] += 1
            return original_request(method, url, **kwargs)

        client.session.request = counted
        result.update(readonly_snapshot(client))
        result.update(status="OBSERVED", credential_snapshot=str(target.relative_to(ROOT)),
                      credential_expiry_UTC=snapshot["expiry"], original_source_unchanged=True)
    except Exception as exc:
        raw = traceback.format_exc().encode()
        with (private / "failure.txt").open("xb") as stream:
            stream.write(raw)
        result.update(error_type=type(exc).__name__,
                      private_error_sha256=hashlib.sha256(raw).hexdigest())
    finally:
        if client is not None:
            client.session.close()
        if session is not None:
            session.close()
    result["completed_epoch"] = time.time()
    with receipt.open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("label")
    args = parser.parse_args()
    print(json.dumps(observe(args.label)))
