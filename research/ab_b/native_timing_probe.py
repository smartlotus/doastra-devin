"""Time exact archived B01 native action replays without policy calls."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import inspect
import json
from pathlib import Path
import signal
import subprocess
import sys
import tarfile
import tempfile
import time

from cloud_preflight import ENV_COMMIT, MODULES, SOURCES, proof, read, write
from throughput_probe import PARENT, PARENT_REF, submit


TARGET = Path(".runtime/ab_b_local_20261110/native_timing_001")
REF = "lotus30/doastra-ab-b-native-timing-20261110-001"
THREAD_TARGET = Path(".runtime/ab_b_local_20261110/native_timing_threads_001")
THREAD_REF = "lotus30/doastra-ab-b-native-threads-20261110-001"
RESULT = "AB_B_NATIVE_TIMING.json"
B02A_COMMIT = "3850cb197fe2d650c3dd3e120c2b73d9ed447c9a"


def worker(spec, scratch, scene, output):
    import os
    import numpy as np
    import mujoco
    import torch
    from ab_b.b02a_worker import ScreenLedger, trace_line
    from ab_b.native_state import integration, load, restore
    from ab_b.qualification import array_sha
    from ab_b.serving import prepare_history

    if (mujoco.__version__ != "3.3.7" or os.environ.get("MUJOCO_GL") != "egl"
            or not torch.cuda.is_available() or torch.cuda.get_device_name(0) != "Tesla T4"):
        raise ValueError("B01 native backend differs")
    torch.set_num_threads(1)
    sys.path.insert(0, str(scene / "environment/src"))
    from env_gym_ee import PushT

    started = time.monotonic()
    ledger_spec = dict(contract_id=spec["profile_id"], min_free_bytes=spec["min_free_bytes"],
                       shards=[dict(limits=spec["limits"])])
    ledger = ScreenLedger(scratch, 1, ledger_spec, started + 300)
    result = dict(status="NATIVE_TIMING_PARTIAL", counts=ledger.counts.copy(), cases=[])

    def record():
        result["counts"] = ledger.counts.copy()
        result["pending"] = ledger.pending
        result["worker_elapsed_s"] = time.monotonic() - started
        temporary = output.with_suffix(".part")
        write(temporary, result)
        temporary.replace(output)

    record()
    for case in spec["timing_cases"]:
        reference = read(scratch / f"CASE_{case}_REFERENCE.json")["trace"]
        if len(reference) != 23:
            raise ValueError("archived reference length differs")
        begin = time.perf_counter()
        env = PushT(scene / "environment/model/human_env.xml", max_steps=1000)
        measurements = dict(case=case, init_s=time.perf_counter()-begin, rows=[])
        result["cases"].append(measurements)
        original_observation = env.get_observation
        renders = []

        def timed_observation():
            begin = time.perf_counter()
            frame = original_observation()
            renders.append(time.perf_counter()-begin)
            return frame

        env.get_observation = timed_observation
        try:
            if env.model.opt.timestep != .002:
                raise ValueError("original SO100 timestep differs")
            ledger.reserve(f"case {case} native restore")
            cut = f"CASE_{case}_CUT.npz"
            begin = time.perf_counter()
            window, pending, metadata = restore(env, mujoco, load(scratch/cut, spec["members"][cut]["sha256"]),
                                                 binding=spec["parent_run"])
            measurements["restore_s"] = time.perf_counter()-begin
            if len(pending) or metadata["step"] != 6:
                raise ValueError("expected empty-queue engineering cut at control 6")
            from OpenGL import GL
            measurements["render_device"] = {name: GL.glGetString(value).decode("utf8") for name, value in
                (("vendor",GL.GL_VENDOR),("renderer",GL.GL_RENDERER),("version",GL.GL_VERSION))}
            ledger.finish()
            renders.clear()
            with (scratch / f"CASE_{case}_TIMING_TRACE.jsonl").open("x", encoding="utf8") as trace:
                for expected in reference:
                    action = np.asarray(expected["action"], dtype=np.float32)
                    lower, upper = map(np.asarray, spec["action_bounds_m"])
                    if not np.all((action >= lower) & (action <= upper)):
                        raise ValueError("archived action outside frozen envelope")
                    begin = time.perf_counter()
                    ledger.reserve(f"case {case} control {expected['step']}", controls=1, physics_steps=50)
                    reserved = time.perf_counter()
                    frame, _, term, trunc, info = env.step(action)
                    advanced = time.perf_counter()
                    window, observation = prepare_history(window[-1], frame,
                        previous_step=env.current_step-1, current_step=env.current_step)
                    actual = dict(step=env.current_step, observation_sha256=observation,
                                  integration_sha256=array_sha(integration(env, mujoco)), action=action.tolist(),
                                  dxy_m=info["dxy"], yaw_deg=info["dyaw"], success=bool(term), truncated=bool(trunc))
                    parity = all(actual[name] == expected[name] for name in actual)
                    if len(renders) != 1:
                        raise ValueError("unexpected native observation count")
                    verified = time.perf_counter()
                    trace_line(trace, actual)
                    traced = time.perf_counter()
                    ledger.finish()
                    finished = time.perf_counter()
                    measurements["rows"].append(dict(
                        step=env.current_step, exact=parity, render_s=renders.pop(),
                        env_step_s=advanced-reserved, verification_s=verified-advanced,
                        trace_s=traced-verified, ledger_s=(reserved-begin)+(finished-traced), total_s=finished-begin,
                    ))
                    if not parity:
                        raise ValueError("action replay changed native state, observation or terminal")
                    if term or trunc:
                        break
                os.fsync(trace.fileno())
            if len(measurements["rows"]) != len(reference):
                raise ValueError("incomplete archived continuation")
            record()
        finally:
            env.close()
    result["status"] = "NATIVE_TIMING_EXACT_REPLAY_COMPLETE"
    record()


def cloud_job(spec):
    from a02_cloud_native import digest
    from a02_cloud_runtime import setup

    working = Path("/kaggle/working")
    detail = working / "NATIVE_TIMING_DETAIL.json"
    state = dict(profile_id=spec["profile_id"], status="NATIVE_TIMING_UNCONFIRMED",
                 automatic_replay=False, teacher_queries=0, teacher_nfe=0, fte_queries=0, optimizer_updates=0)
    started = time.monotonic()

    def deadline(*_):
        raise TimeoutError("bounded native timing deadline")

    signal.signal(signal.SIGALRM, deadline)
    signal.alarm(spec["active_seconds"])
    try:
        if datetime.now(timezone.utc) >= datetime.fromisoformat(spec["latest_compute_start_utc"]):
            raise TimeoutError("native timing start window elapsed")
        archive, = list(Path("/kaggle/input").rglob("AB_B_B01_NATIVE.tar"))
        if (archive.stat().st_size, digest(archive)) != (spec["parent_archive"]["bytes"], spec["parent_archive"]["sha256"]):
            raise ValueError("B01 mounted archive differs")
        with tempfile.TemporaryDirectory(prefix="ab-b-native-timing-", dir=working) as directory:
            scratch = Path(directory)
            with tarfile.open(archive, "r:") as body:
                for name, pin in spec["members"].items():
                    member = body.getmember(name)
                    if not member.isfile() or member.size != pin["bytes"]:
                        raise ValueError("B01 member size differs")
                    payload = body.extractfile(member).read(pin["bytes"]+1)
                    if (len(payload), sha256(payload).hexdigest()) != (pin["bytes"], pin["sha256"]):
                        raise ValueError("B01 member digest differs")
                    (scratch/name).write_bytes(payload)
            python, env, scene, _, _ = setup(spec, scratch)
            if spec["render_threads"] is not None:
                env["LP_NUM_THREADS"] = str(spec["render_threads"])
            state["render_environment"] = {key:env.get(key) for key in (
                "NVIDIA_DRIVER_CAPABILITIES","LIBGL_ALWAYS_SOFTWARE","MUJOCO_EGL_DEVICE_ID",
                "LP_NUM_THREADS","__EGL_VENDOR_LIBRARY_FILENAMES")}
            state["graphics_libraries"] = sorted({str(path) for folder in (
                "/usr/lib/x86_64-linux-gnu","/usr/local/nvidia/lib64","/usr/share/glvnd/egl_vendor.d")
                for pattern in ("libEGL*","libGLX_nvidia*","*nvidia*.json")
                for path in Path(folder).glob(pattern)})[:40]
            for name, pin in spec["so100_files"].items():
                path = scene/name
                if (path.stat().st_size, digest(path)) != (pin["bytes"], pin["sha256"]):
                    raise ValueError("original SO100 file differs")
            state["setup_elapsed_s"] = time.monotonic()-started
            spec_path = scratch/"SPEC.json"
            write(spec_path, {key: value for key, value in spec.items() if key != "native_lock_function"})
            command = [str(python), "-I", "-B", "-c",
                       "import runpy,sys;sys.path.insert(0,sys.argv.pop(1));runpy.run_module('ab_b.timing_child',run_name='__main__')",
                       str(timing_sources), str(spec_path), str(scratch), str(scene), str(detail)]
            try:
                subprocess.run(command, env=env, check=True,
                               timeout=max(1,spec["active_seconds"]-(time.monotonic()-started)))
            finally:
                if (scratch/"LEDGER.json").is_file():
                    state["ledger"] = read(scratch/"LEDGER.json")
            state["profile"] = read(detail)
            state["status"] = state["profile"]["status"]
    except Exception as error:
        state["error_type"] = type(error).__name__
        if detail.is_file():
            state["profile"] = read(detail)
    finally:
        signal.alarm(0)
    state["elapsed_s"] = time.monotonic()-started
    write(working/spec["result"], state)


def prepare(project, target, ref=REF, render_threads=None):
    parent = project/PARENT
    frozen, accepted = read(parent/"FREEZE.json"), read(parent/"ACCEPTANCE.json")
    publication = accepted["publication"]
    if (accepted["status"] != "B01_NATIVE_QUALIFICATION_ACCEPTED"
            or publication["uploaded"]["provider_readback"] != "FULL_BYTE_SHA256_PASS"):
        raise ValueError("accepted durable B01 required")
    pins = {row["name"]: row for row in publication["archive"]["files"]}
    members = [f"CASE_{case}_{suffix}" for case in (1,5) for suffix in ("CUT.npz","REFERENCE.json")]
    spec = dict(frozen["spec"], profile_id=ref.split("/doastra-")[-1], parent_run=frozen["run_id"],
                parent_archive=publication["uploaded"], members={name:pins[name] for name in members},
                result=RESULT, timing_cases=[1,5], active_seconds=600, render_threads=render_threads,
                latest_compute_start_utc=(datetime.now(timezone.utc)+timedelta(hours=3)).isoformat(),
                limits=dict(controls=46, physics_steps=2300, teacher_queries=0, teacher_nfe=0,
                            fte_queries=0,resets=0,optimizer_updates=0))
    spec["native_lock_function"] = read(project/".runtime/ab_a_cloud/ab_a_a02_native_20261110_005/SAVE_ATTEMPT.json")["spec"]["native_lock_function"]
    inherited = {name:subprocess.check_output(["git","show",f"{ENV_COMMIT}:research/ab_a/{name}"],cwd=project).decode("utf8") for name in MODULES}
    sources = {name:Path(__file__).with_name(name).read_text(encoding="utf8") for name in
               ("native_policy.py","native_state.py","serving.py","qualification.py")}
    if any(sha256(body.encode()).hexdigest()!=frozen["sources_sha256"][name] for name,body in sources.items()):
        raise ValueError("qualified B01 source drift")
    sources["b02a_worker.py"] = subprocess.check_output(
        ["git","show",f"{B02A_COMMIT}:research/ab_b/b02a_worker.py"],cwd=project).decode("utf8")
    screen = read(project/".runtime/ab_b_local_20261110/b02a/CONTRACT_FROZEN.json")
    if sha256(sources["b02a_worker.py"].encode()).hexdigest()!=screen["sources_sha256"]["b02a_worker.py"]:
        raise ValueError("qualified screen ledger source differs")
    sources["timing_child.py"] = (
        "import json,sys,time\nfrom pathlib import Path\n"+inspect.getsource(read)+"\n"+inspect.getsource(write)
        +"\n"+inspect.getsource(worker)+"\nworker(read(Path(sys.argv[1])),*(Path(x) for x in sys.argv[2:]))\n")
    code = (
        "from datetime import datetime,timezone\nfrom hashlib import sha256\nimport json,signal,subprocess,sys,tarfile,tempfile,time\nfrom pathlib import Path\n"
        +inspect.getsource(read)+"\n"+inspect.getsource(write)+"\n"+inspect.getsource(cloud_job)
        +"\nwith tempfile.TemporaryDirectory(prefix='ab-b-native-timing-src-') as temp:\n"
        +"    timing_sources=Path(temp)\n"
        +f"    for name,body in {inherited!r}.items():\n        (timing_sources/name).write_text(body,encoding='utf8')\n"
        +"    (timing_sources/'ab_b').mkdir()\n"
        +f"    for name,body in {sources!r}.items():\n        (timing_sources/'ab_b'/name).write_text(body,encoding='utf8')\n"
        +"    sys.path.insert(0,str(timing_sources))\n"+f"    cloud_job({spec!r})\n")
    compile(code, ref, "exec")
    compile(sources["timing_child.py"], "timing_child.py", "exec")
    target.mkdir(exist_ok=False)
    write(target/"notebook.ipynb",dict(nbformat=4,nbformat_minor=5,
        metadata={"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"}},
        cells=[dict(cell_type="code",id="ab-b-native-timing",execution_count=None,metadata={},outputs=[],source=code.splitlines(True))]))
    result = dict(ref=ref, notebook=proof(target/"notebook.ipynb"),parent=proof(parent/"ACCEPTANCE.json"),
                  parent_ref=PARENT_REF,parent_kernel=144225368,parent_version=1,datasets=SOURCES,
                  latest_compute_start_utc=spec["latest_compute_start_utc"], lease_seconds=1500,active_seconds=600,
                  maximum_controls=46,maximum_physics_steps=2300,maximum_restores=2,
                  maximum_teacher_queries=0,maximum_teacher_nfe=0,optimizer_updates=0,automatic_replay=False,
                  timing_cases=[1,5],render_threads=render_threads,
                  question="Separate rendering, physics, verification, trace and exact screen ledger costs while reproducing original native states.")
    write(target/"FREEZE.json",result)
    return result


def observe(project, target, ref=REF):
    import requests
    from research.kaggle_adapter_20261024.account import authenticated_api
    from kagglesdk.kernels.types.kernels_api_service import (
        ApiGetKernelRequest, ApiGetKernelSessionStatusRequest, ApiListKernelSessionOutputRequest,
    )

    frozen, saved = read(target/"FREEZE.json"), read(target/"SAVE_RESPONSE.json")
    if frozen["notebook"] != proof(target/"notebook.ipynb") or frozen["ref"] != ref:
        raise ValueError("native timing notebook drift")
    owner, slug = ref.split("/")

    def request(kind):
        value = kind()
        value.user_name, value.kernel_slug = owner, slug
        return value

    api = authenticated_api()
    with api.build_kaggle_client() as client:
        service = client.kernels.kernels_api_client
        actual = service.get_kernel(request(ApiGetKernelRequest))
        metadata = actual.metadata
        if (metadata.ref,metadata.id,metadata.current_version_number,metadata.is_private) != (ref,saved["kernelId"],1,True):
            raise ValueError("exact private native timing identity differs")
        code = lambda book: ["".join(cell["source"]) for cell in book["cells"] if cell["cell_type"]=="code"]
        if code(json.loads(actual.blob.source)) != code(read(target/"notebook.ipynb")):
            raise ValueError("saved native timing source differs")
        status = service.get_kernel_session_status(request(ApiGetKernelSessionStatusRequest)).status.name
        result = dict(ref=ref,kernel_id=metadata.id,version=1,provider_status=status,
                      notebook_sha256=frozen["notebook"]["sha256"],automatic_replay=False,
                      observed_utc=datetime.now(timezone.utc).isoformat())
        if status not in {"COMPLETE","ERROR","CANCELLED","CANCELED","CANCEL_ACKNOWLEDGED"}:
            return result
        query = request(ApiListKernelSessionOutputRequest)
        query.page_size = 50
        listing = service.list_kernel_session_output(query)
    if listing.next_page_token:
        raise ValueError("native timing output index exceeded bound")
    matches = [item for item in listing.files or [] if item.file_name==RESULT]
    if len(matches)!=1:
        raise ValueError("compact timing output unavailable")
    with requests.get(matches[0].url,stream=True,timeout=(15,30)) as response:
        response.raise_for_status()
        raw = response.raw.read(65537,decode_content=True)
    if len(raw)>65536:
        raise ValueError("native timing compact output exceeded bound")
    payload = json.loads(raw)
    if (payload["profile_id"] != ref.split("/doastra-")[-1] or payload["automatic_replay"]
            or any(payload[key] for key in ("teacher_queries","teacher_nfe","fte_queries","optimizer_updates"))):
        raise ValueError("native timing scientific scope differs")
    ledger = payload.get("ledger",{}).get("counts",{})
    if ledger and (ledger["controls"]>46 or ledger["physics_steps"]!=50*ledger["controls"]
                   or any(ledger[key] for key in ("resets","teacher_queries","teacher_nfe","fte_queries","optimizer_updates"))):
        raise ValueError("native timing ledger exceeded scope")
    result.update(result_sha256=sha256(raw).hexdigest(),result=payload)
    terminal = target/"PROFILE_TERMINAL.json"
    if terminal.exists():
        previous = read(terminal)
        if previous["result_sha256"]!=result["result_sha256"]:
            raise ValueError("exact saved native output changed")
        return previous
    write(terminal,result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation",choices=("prepare","submit","observe"))
    parser.add_argument("--project-root",type=Path,required=True)
    parser.add_argument("--single-render-thread",action="store_true")
    args=parser.parse_args()
    project=args.project_root.resolve(strict=True)
    sys.path.insert(0,str(project))
    target, ref = (THREAD_TARGET,THREAD_REF) if args.single_render_thread else (TARGET,REF)
    action = {"prepare":lambda p,t:prepare(p,t,ref,1 if args.single_render_thread else None),
              "submit":lambda p,t:submit(p,t,ref),"observe":lambda p,t:observe(p,t,ref)}[args.operation]
    try:
        print(json.dumps(action(project,project/target),indent=2))
    except Exception as error:
        raise SystemExit(f"Native timing {args.operation} stopped ({type(error).__name__}).") from None
