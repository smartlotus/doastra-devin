"""Small, read-only Kaggle RPC client for the existing long120 Save.

Uses the installed Kaggle SDK's production RPC, bearer authentication, request
fields and worker-status enum; avoids importing that SDK under host RAM pressure.
It never submits, cancels, uploads or changes a worker's observation files.
"""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import ssl
import time
import urllib.error
import urllib.request

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
RUNTIME = ROOT / ".runtime/ab_b_local_20261110/long_block_correction_001"
REF = "lotus30/doastra-ab-b-long-block-correction-20261114-001"
STATUS = ("QUEUED", "RUNNING", "COMPLETE", "ERROR", "CANCEL_REQUESTED", "CANCEL_ACKNOWLEDGED", "NEW_SCRIPT")


def require(value, message):
    if not value:
        raise ValueError(message)


def validate(before, state, after, saved, prepared, notebook):
    require(saved["kernelId"] == 144951974 and saved["versionNumber"] == 1
            and saved["ref"] == "/code/" + REF and prepared["ref"] == REF
            and prepared["notebook"] == dict(bytes=len(notebook), sha256=sha256(notebook).hexdigest()),
            "Original saved identity or notebook proof differs")
    require(before["blob"]["source"] == after["blob"]["source"], "Provider source changed during observation")
    for reply in (before, after):
        meta = reply["metadata"]
        require((meta["ref"], meta["id"], meta["currentVersionNumber"], meta["isPrivate"])
                == (REF, 144951974, 1, True), "Provider original private version differs")
    code = lambda book: ["".join(c["source"]) for c in book["cells"] if c["cell_type"] == "code"]
    require(code(json.loads(before["blob"]["source"])) == code(json.loads(notebook)), "Provider saved code differs")
    require(isinstance(state, dict) and set(state) <= {"status", "failureMessage"}, "Unexpected status response")
    value = state.get("status", 0)  # Installed SDK defaults an omitted proto enum to QUEUED.
    if type(value) is int:
        require(0 <= value < len(STATUS), "Unknown worker enum")
        value = STATUS[value]
    require(isinstance(value, str) and value in STATUS, "Unknown worker status")
    return dict(provider_status=value, failure_message_present=bool(state.get("failureMessage")),
                kernel_id=144951974, version=1, ref=REF, private=True,
                notebook_sha256=prepared["notebook"]["sha256"], source_checked_twice=True)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise ValueError("Authenticated RPC redirect refused")


def observe():
    folder = RUNTIME / "shard_01"
    saved = json.loads((folder / "SAVE_RESPONSE.json").read_bytes())
    prepared = json.loads((folder / "SHARD_PREPARED.json").read_bytes())
    notebook = (folder / "notebook.ipynb").read_bytes()
    token = (ROOT / ".runtime/kaggle_adapter_20261024/private/access_token").read_text(encoding="utf8").strip()
    require(token and not any(c.isspace() for c in token), "Invalid existing token format")
    proxy = "http://127.0.0.1:1089"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler(dict(http=proxy, https=proxy)),
        urllib.request.HTTPSHandler(context=ssl.create_default_context()), NoRedirect())
    started = time.monotonic()

    def rpc(method, payload):
        require(time.monotonic() - started < 45, "Observation request budget exhausted")
        request = urllib.request.Request("https://api.kaggle.com/v1/kernels.KernelsApiService/" + method,
            data=json.dumps(payload).encode(), headers={"Content-Type":"application/json",
            "User-Agent":"kaggle-api/v1.7.0", "Authorization":"Bearer " + token}, method="POST")
        with opener.open(request, timeout=10) as response:
            require(response.status == 200 and response.headers.get_content_type() == "application/json",
                    "Unexpected RPC HTTP response")
            body = response.read(1024 * 1024 + 1)
            require(len(body) <= 1024 * 1024, "RPC response exceeds bounded readback")
        return json.loads(body)

    query = dict(userName="lotus30", kernelSlug=REF.split("/")[1])
    before = rpc("GetKernel", query)
    state = rpc("GetKernelSessionStatus", dict(query, versionLabel="v1"))
    after = rpc("GetKernel", query)
    return validate(before, state, after, saved, prepared, notebook)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    require(output.parent == RUNTIME.resolve() and not output.exists(), "Use a new small receipt in the original runtime")
    try:
        result = observe()
    except Exception as error:
        result = dict(provider_status="READ_UNAVAILABLE", error_type=type(error).__name__,
                      kernel_id=144951974, version=1)
    result.update(observed_utc=datetime.now(timezone.utc).isoformat(), scientific_replay=False,
                  checker_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    with output.open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result), flush=True)
