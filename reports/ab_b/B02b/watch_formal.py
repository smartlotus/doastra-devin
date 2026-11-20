"""Bounded read-only observation of one saved formal Kaggle seed group."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import time


TERMINAL = {"COMPLETE", "ERROR", "CANCELLED", "CANCELED"}


def write(path, value):
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf8")
    os.replace(temporary, path)


def live_progress(api, request):
    """Read the replayable live event prefix without holding a long connection."""
    training, episodes = {}, {}
    status, read_bytes = "LIVE_PREFIX_READ", 0
    try:
        with api.build_kaggle_client() as client:
            http = client.http_client()
            http._init_session()
            proxy = os.environ.get("AB_B_KAGGLE_PROXY", "http://127.0.0.1:1089")
            http._session.proxies.update(http=proxy, https=proxy)
            send = http._session.send

            def bounded_send(prepared, **kwargs):
                kwargs["timeout"] = (8, 4)
                return send(prepared, **kwargs)

            http._session.send = bounded_send
            until = time.monotonic() + 12
            response = client.kernels.kernels_api_client.get_kernel_session_logs_stream(request)
            with response:
                if "text/event-stream" not in response.headers.get("Content-Type", ""):
                    return dict(status="LIVE_STREAM_UNAVAILABLE")
                for line in response.iter_lines(chunk_size=128):
                    read_bytes += len(line)
                    if read_bytes > 128 * 1024 or time.monotonic() > until:
                        break
                    if not line.startswith(b"data: ") or b"_boundary" not in line:
                        continue
                    event = json.loads(json.loads(line[6:])["data"])
                    if event.get("event") == "training_boundary":
                        training[event["endpoint"]] = event
                    elif event.get("event") == "evaluation_boundary":
                        episodes[event["endpoint"], event["root"]] = event
    except (OSError, ValueError) as error:
        status = "LIVE_PREFIX_READ_ENDED_" + type(error).__name__
    return dict(status=status, training=list(training.values()), observed_evaluation_rows=len(episodes),
                latest_evaluation=max(episodes.values(), key=lambda row: row["completed_rows"], default=None),
                read_bytes=read_bytes)


def read_once(folder):
    # The existing WMI dispatcher sets the working directory to the project.
    sys.path.insert(0, str(Path.cwd()))
    from research.kaggle_adapter_20261024.account import authenticated_api
    from research.b1_remaining_kaggle_20261025.provider_snapshot import sdk_read
    from kagglesdk.kernels.types.kernels_api_service import (
        ApiGetKernelRequest, ApiGetKernelSessionLogsStreamRequest, ApiGetKernelSessionStatusRequest,
    )

    saved = json.loads((folder / "SAVE_RESPONSE.json").read_bytes())
    prepared = json.loads((folder / "SHARD_PREPARED.json").read_bytes())
    ref = saved["ref"].removeprefix("/code/")
    notebook = (folder / "notebook.ipynb").read_bytes()
    assert saved["versionNumber"] == 1 and ref == prepared["ref"]
    assert sha256(notebook).hexdigest() == prepared["notebook"]["sha256"]
    api = authenticated_api()

    def query(kind):
        request = kind()
        request.user_name, request.kernel_slug = ref.split("/")
        return request

    def check_identity():
        actual = sdk_read(api, "get_kernel", query(ApiGetKernelRequest))
        meta = actual.metadata
        if ((meta.ref, meta.id, meta.current_version_number, meta.is_private)
                != (ref, saved["kernelId"], 1, True)):
            raise ValueError("exact saved private kernel changed")
        return actual.blob.source

    before = check_identity()
    state = sdk_read(api, "get_kernel_session_status", query(ApiGetKernelSessionStatusRequest))
    after = check_identity()
    local = json.loads(notebook)
    code = lambda book: ["".join(cell["source"]) for cell in book["cells"] if cell["cell_type"] == "code"]
    if before != after or code(json.loads(before)) != code(local):
        raise ValueError("saved source differs from the frozen notebook")
    row = dict(observed_utc=datetime.now(timezone.utc).isoformat(), contract_id=prepared["contract_id"],
                shard=prepared["shard"], ref=ref, kernel_id=saved["kernelId"], version=1,
                provider_status=state.status.name, notebook_sha256=prepared["notebook"]["sha256"])
    if state.status.name == "RUNNING":
        request = query(ApiGetKernelSessionLogsStreamRequest)
        request.version_label = "v1"
        request.wait_for_logs_url_seconds = 5
        row["live_progress"] = live_progress(api, request)
    return row


def watch(folder, seconds):
    # An exclusive log ensures one independent watcher per exact provider save.
    with (folder / "OBSERVATION.jsonl").open("x", encoding="utf8") as log:
        write(folder / "OBSERVER_OWNER.json", dict(pid=os.getpid(),
              started_utc=datetime.now(timezone.utc).isoformat(), path=str(folder)))
        started = time.monotonic()
        delay = 300
        while time.monotonic() - started < seconds:
            try:
                poll = subprocess.run([sys.executable, "-B", __file__, "once", str(folder)],
                                      timeout=60, capture_output=True, check=True)
                row = json.loads(poll.stdout)
            except (subprocess.SubprocessError, ValueError) as error:
                row = dict(observed_utc=datetime.now(timezone.utc).isoformat(),
                           provider_status="READ_UNAVAILABLE", error_type=type(error).__name__)
            log.write(json.dumps(row) + "\n")
            log.flush()
            if row["provider_status"] != "READ_UNAVAILABLE":
                write(folder / "PROVIDER_STATUS.json", row)
            if row["provider_status"] in TERMINAL:
                write(folder / "OBSERVER_REPORT.json", dict(row, observation_status="TERMINAL_OBSERVED"))
                return
            time.sleep(min(delay, max(0, seconds - (time.monotonic() - started))))
            delay = min(900, delay * 2)
        write(folder / "OBSERVER_REPORT.json", dict(observation_status="OBSERVATION_TIMEOUT",
              observed_utc=datetime.now(timezone.utc).isoformat(), automatic_replay=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("once", "watch"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("--seconds", type=int, default=15500)
    args = parser.parse_args()
    folder = args.folder.resolve(strict=True)
    if args.operation == "once":
        try:
            print(json.dumps(read_once(folder)))
        except Exception as error:
            print(json.dumps(dict(error_type=type(error).__name__)))
            raise SystemExit(1) from None
    else:
        if not 1 <= args.seconds <= 28800:
            parser.error("bounded observer seconds required")
        watch(folder, args.seconds)
