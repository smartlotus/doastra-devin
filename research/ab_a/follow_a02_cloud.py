"""Observe the existing A02 Save and publish its completed archive once."""

import argparse
import json
import os
import time

import operate_a02_ci_publish as publisher
import operate_a02_native_runtime as runtime


SOURCE_COMMIT = "7dd8f4458194a0fe1fd7fb605a145ae4d5690739"
PENDING = {"CLOUD_TRANSFER_EVENT_PENDING", "queued", "in_progress", "waiting", "requested", "pending"}


def follow(api, seconds, interval):
    case = runtime.CURRENT_COMPUTE
    run_id, slug = runtime.CASES[case]
    folder = runtime.ROOT / run_id
    saved = runtime.read(folder / "SAVE_RESPONSE.json")
    if (type(saved["kernelId"]) is not int or saved["kernelId"] <= 0 or saved["versionNumber"] != 1
            or saved["ref"].removeprefix("/code/").lstrip("/") != "lotus30/" + slug):
        raise ValueError("The confirmed Save differs from the bound notebook")
    expected = (saved["kernelId"], saved["versionNumber"], run_id)
    if publisher.FOLDER.parent != folder:
        raise ValueError("The archive directory differs from the frozen compute")
    deadline = time.monotonic() + seconds
    previous = None

    def event(state, **fields):
        nonlocal previous
        if state != previous:
            print(json.dumps(dict(state=state, run_id=run_id, automatic_replay=False, **fields)), flush=True)
            previous = state

    def wait():
        time.sleep(max(0, min(interval, deadline - time.monotonic())))

    while time.monotonic() < deadline:
        publisher.allowed()
        identity = runtime.observe(api, case)
        if tuple(identity[key] for key in ("kernel_id", "version", "run_id")) != expected:
            raise ValueError("Unexpected Kaggle Save")
        status = identity["provider_status"]
        event(status, kernel_id=expected[0], version=expected[1])
        if status in runtime.TERMINAL:
            if status != "COMPLETE":
                return 2
            break
        wait()
    else:
        event("OBSERVATION_WINDOW_EXPIRED")
        return 3

    with publisher.writer():
        if not (publisher.FOLDER / "TRANSFER_ATTEMPT.json").exists():
            attempt = publisher.dispatch(SOURCE_COMMIT)
            event("CLOUD_TRANSFER_DISPATCHED", drive_file_id=attempt["drive_file_id"])
    while time.monotonic() < deadline:
        with publisher.writer():
            result = publisher.observe()
        status = result["status"]
        event(status, github_run=result.get("github_run"))
        if status not in PENDING:
            return 0 if (publisher.FOLDER / "ACCEPTANCE.json").is_file() else 4
        wait()
    event("OBSERVATION_WINDOW_EXPIRED_RECONCILE_TRANSFER")
    return 3


def main():
    from research.kaggle_adapter_20261024.account import authenticated_api

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=int, default=5400, choices=range(60, 10801), metavar="60..10800")
    args = parser.parse_args()
    os.environ.setdefault("AB_A_DRIVE_PROXY", "")
    try:
        return follow(authenticated_api(), args.seconds, 40)
    except Exception as error:
        print(json.dumps(dict(state="RECONCILE_SAME_RUN", error_type=type(error).__name__,
                              run_id=runtime.CASES[runtime.CURRENT_COMPUTE][0], automatic_replay=False)), flush=True)
        return 5


if __name__ == "__main__":
    raise SystemExit(main())
