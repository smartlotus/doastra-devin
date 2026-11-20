"""Preserve bounded Colab qualification evidence, including technical failures."""
from hashlib import sha256
import io
import json
from pathlib import Path
import signal
import sys
import tarfile
import time
import traceback

import requests

from qualify_native import (CAUSAL_COMPLETE, CAUSAL_PACKET, FORMAL_COMPLETE, FORMAL_PACKET,
                            PROFILE_COMPLETE, PROFILE_PACKET, PILOT_COMPLETE, PILOT_PACKET, run, _write)


def publish(directory, config, token):
    include = [directory / name for name in ("INPUT_WITNESS.json", "RESULT.json", "TERMINAL.json")]
    if (directory / "output").is_dir():
        include.extend(sorted((directory / "output").glob("*.json*")))
    include = [path for path in include if path.is_file() and not path.is_symlink()]
    if sum(path.stat().st_size for path in include) > config["output_cap_bytes"] - 12 * 1024:
        raise ValueError("Native qualification evidence exceeds its archive bound")
    with io.BytesIO() as stream:
        with tarfile.open(fileobj=stream, mode="w", format=tarfile.USTAR_FORMAT) as tar:
            for path in include:
                tar.add(path, arcname=path.relative_to(directory).as_posix(), recursive=False)
        archive = stream.getvalue()
    if len(archive) > config["output_cap_bytes"]:
        raise ValueError("Native qualification archive exceeds its final bound")
    storage = config["storage"]
    boundary = "doastra_native_" + storage["id"]
    metadata = json.dumps(dict(id=storage["id"], name=storage["name"], parents=[storage["folder_id"]],
                               mimeType="application/x-tar"))
    body = (f"--{boundary}\r\nContent-Type: application/json\r\n\r\n{metadata}\r\n"
            f"--{boundary}\r\nContent-Type: application/x-tar\r\n\r\n").encode() + archive
    body += f"\r\n--{boundary}--\r\n".encode()
    with requests.post("https://www.googleapis.com/upload/drive/v3/files",
                       params={"uploadType": "multipart", "fields": "id"},
                       headers={"Content-Type": f"multipart/related; boundary={boundary}",
                                "Authorization": "Bearer " + token}, data=body, timeout=(10, 25),
                       allow_redirects=False) as response:
        response.raise_for_status()
        if response.json()["id"] != storage["id"]:
            raise ValueError("Drive archive object differs")
    return dict(file_id=storage["id"], bytes=len(archive), sha256=sha256(archive).hexdigest())


def timeout(*_args):
    raise TimeoutError("Colab qualification processing deadline reached")


def main(folder):
    config = json.loads((folder / "CONFIG.json").read_bytes())
    packet_path = folder / "PACKET.json"
    data = packet_path.read_bytes()
    assert sha256(data).hexdigest() == config["packet_sha256"]
    packet = json.loads(data)
    private = folder / "SOURCE_ACCESS.once.json"
    access = json.loads(private.read_bytes())
    private.unlink()
    started = time.time()
    formal = packet["status"] == FORMAL_PACKET
    causal = packet["status"] == CAUSAL_PACKET
    pilot = packet["status"] == PILOT_PACKET
    if formal:
        failure, success = "COLAB_REFLECTED_COMPARISON_INCOMPLETE", FORMAL_COMPLETE
    elif causal:
        failure, success = "COLAB_CAUSAL_PREFIX_INCOMPLETE", CAUSAL_COMPLETE
    elif packet["status"] == PROFILE_PACKET:
        failure, success = "COLAB_RENDER_PROFILE_INCOMPLETE", PROFILE_COMPLETE
    elif pilot:
        failure, success = "COLAB_CONDITIONAL_ROOT_INCOMPLETE", PILOT_COMPLETE
    else:
        failure, success = "COLAB_NATIVE_PREFIX_NOT_QUALIFIED", "COLAB_NATIVE_PREFIXES_EXACT"
    terminal = dict(status=failure, contract_id=packet["runtime"]["contract_id"],
                    automatic_replay=False, optimizer_updates=0, teacher_queries=0, error_type=None)
    try:
        signal.signal(signal.SIGALRM, timeout)
        signal.alarm(max(1, int(config["stop_new_work_epoch"] - started)))
        result = run(config, access, packet, folder)
        terminal.update(status=result["status"], counts=result["counts"], cases=result["cases"])
        if formal:
            terminal["opposite_successes"] = result["opposite_successes"]
    except Exception as exc:
        terminal.update(error_type=type(exc).__name__,
                        http_status=getattr(getattr(exc, "response", None), "status_code", None),
                        locations=[dict(file=Path(row.filename).name, line=row.lineno, function=row.name)
                                   for row in traceback.extract_tb(exc.__traceback__)[-8:]])
    finally:
        signal.alarm(0)
    terminal["elapsed_seconds"] = time.time() - started
    _write(folder / "TERMINAL.json", terminal)
    try:
        upload = access["drive_access"]
        if pilot:
            from pilot_archive_access import select_upload_token

            upload = select_upload_token(folder, access, config["stop_new_work_epoch"]+config["closeout_seconds"])
        archive = publish(folder, config, upload)
    except Exception as exc:
        archive = dict(error_type=type(exc).__name__, http_status=getattr(getattr(exc, "response", None), "status_code", None))
    _write(folder / "FINAL.json", dict(terminal=terminal, archive=archive))
    return 0 if terminal["status"] == success and "sha256" in archive else 2


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]).resolve()))
