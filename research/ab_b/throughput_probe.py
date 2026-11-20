"""Profile exact G05 DDIM25 on an already opened B01 engineering cut."""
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
from cuda_graph import capture_unet_graph, install_unet_graph


PARENT = Path(".runtime/ab_b_local_20261110/cloud_native_001")
PARENT_REF = "lotus30/doastra-ab-b-so100-native-20261110-001"
TARGET = Path(".runtime/ab_b_local_20261110/throughput_probe_001")
REF = "lotus30/doastra-ab-b-ddim25-throughput-20261110-001"
GRAPH_TARGET = Path(".runtime/ab_b_local_20261110/throughput_graph_001")
GRAPH_REF = "lotus30/doastra-ab-b-ddim25-graph-20261110-001"
COMPARE_TARGET = Path(".runtime/ab_b_local_20261110/throughput_graph_compare_001")
COMPARE_REF = "lotus30/doastra-ab-b-ddim25-graph-compare-20261110-001"
LAYOUT_TARGET = Path(".runtime/ab_b_local_20261110/throughput_graph_layout_001")
LAYOUT_REF = "lotus30/doastra-ab-b-ddim25-graph-layout-20261110-001"
RESULT = "AB_B_DDIM25_THROUGHPUT.json"
ACTIVE_SECONDS = 1200
LEASE_SECONDS = 1500


def compare_unet_graph(torch, policy, sample, result, record):
    import numpy as np

    model = policy.model
    original = model.unet.forward
    steps = []

    def remember(x, timestep, global_cond):
        output = original(x, timestep, global_cond)
        steps.append(((x.clone(), timestep.clone(), global_cond.clone()), output.clone()))
        return output

    model.unet.forward = remember
    eager, baseline = sample("baseline", 0)
    result["queries"].append(baseline)
    result["diagnostic_status"] = "DDIM25_GRAPH_BASELINE_MISMATCH"
    record()
    if not baseline["exact_B01"]:
        return
    if len(steps) != 25:
        raise ValueError("original DDIM25 denoiser count differs")
    result["diagnostic_status"] = "DDIM25_GRAPH_COMPARISON_PARTIAL"
    result["steps"] = []
    record()
    with torch.inference_mode():
        replay, buffers = capture_unet_graph(torch, original, steps[0][0], result)
        for index, (inputs, expected) in enumerate(steps):
            captured = replay(*inputs).clone()
            eager_static = original(*buffers)
            result["steps"].append(dict(index=index, timestep=int(inputs[1].item()),
                eager_static_exact=torch.equal(eager_static, expected),
                graph_vs_eager_static_exact=torch.equal(captured, eager_static),
                eager_static_max_abs=float((eager_static-expected).abs().max().item()),
                graph_vs_eager_static_max_abs=float((captured-eager_static).abs().max().item())))
            record()
    model.unet.forward = replay
    graphed, candidate = sample("cuda_graph", 0)
    result["queries"].append(candidate)
    result["raw_action_max_abs_m"] = float(np.max(np.abs(graphed-eager)))
    result["executed_H6_max_abs_m"] = float(np.max(np.abs(graphed[1:7]-eager[1:7])))
    result["diagnostic_status"] = "DDIM25_GRAPH_STEP_COMPARISON_COMPLETE"
    record()


def check_graph_layout(torch, policy, sample, result, record):
    import numpy as np

    unet = policy.model.unet
    original = unet.forward
    observed = []

    def remember(x, timestep, global_cond):
        output = original(x, timestep, global_cond)
        index = len(observed)
        observed.append(((x, timestep, global_cond), output.clone()) if index in (0, 1, 24) else None)
        return output

    def layout(inputs):
        return tuple((tuple(value.shape), value.stride(), str(value.dtype)) for value in inputs)

    unet.forward = remember
    eager, baseline = sample("baseline", 0)
    result["queries"].append(baseline)
    result["diagnostic_status"] = "DDIM25_GRAPH_LAYOUT_BASELINE_MISMATCH"
    record()
    if not baseline["exact_B01"]:
        return
    if len(observed) != 25:
        raise ValueError("original DDIM25 denoiser count differs")

    result["diagnostic_status"] = "DDIM25_GRAPH_LAYOUT_PARTIAL"
    result["eager_layout_checks"] = []
    with torch.inference_mode():
        for index in (0, 1, 24):
            inputs, expected = observed[index]
            copies = tuple(value.clone() for value in inputs)
            repeated, copied = original(*inputs), original(*copies)
            result["eager_layout_checks"].append(dict(
                index=index, original_layout=layout(inputs), copy_layout=layout(copies),
                original_offsets=[value.storage_offset() for value in inputs],
                copy_offsets=[value.storage_offset() for value in copies],
                same_input_exact=torch.equal(repeated, expected),
                copied_input_exact=torch.equal(copied, expected),
                copied_input_max_abs=float((copied-expected).abs().max().item()),
            ))
            record()
    del observed, inputs, expected, copies, repeated, copied

    graphs = {}
    result["graph_layouts"] = []

    def forward(x, timestep, global_cond):
        inputs = (x, timestep, global_cond)
        key = layout(inputs)
        if key not in graphs:
            if len(graphs) >= 2:
                raise ValueError("more than two native UNet layouts")
            timing = {}
            replay, buffers = capture_unet_graph(torch, original, inputs, timing)
            if layout(buffers) != key:
                raise ValueError("static input layout differs from native layout")
            graphs[key] = replay
            result["graph_layouts"].append(dict(layout=key, **timing))
        return graphs[key](*inputs)

    unet.forward = forward
    for repeat in range(2):
        candidate, evidence = sample("cuda_graph_layout", repeat)
        evidence["raw_action_max_abs_m"] = float(np.max(np.abs(candidate-eager)))
        evidence["executed_H6_max_abs_m"] = float(np.max(np.abs(candidate[1:7]-eager[1:7])))
        result["queries"].append(evidence)
        result["diagnostic_status"] = ("DDIM25_GRAPH_LAYOUT_PARITY_MISMATCH" if not evidence["exact_B01"]
                                       else "DDIM25_GRAPH_LAYOUT_COMPLETE" if repeat == 1
                                       else "DDIM25_GRAPH_LAYOUT_PARTIAL")
        record()
        if not evidence["exact_B01"]:
            return


def profile_worker(spec, cut, reference, teacher, heads, out):
    import numpy as np
    import torch
    from ab_b.native_policy import DDIM25, _conditioning
    from ab_b.native_state import load
    from ab_b.serving import CAMERAS, STATE_NAMES, prepare_history

    if not torch.cuda.is_available() or torch.cuda.get_device_name(0) != spec["accelerator"]:
        raise ValueError("qualified T4 backend required")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    setup_started = time.perf_counter()
    policy = DDIM25(teacher, heads, spec["teacher_files"], spec["head_files"], "cuda:0")
    packet = load(cut, spec["members"]["CASE_1_CUT.npz"]["sha256"])
    metadata = json.loads(packet["metadata"].item())
    frames = [dict({name: packet[name][i] for name in CAMERAS},
                   **{name: packet["joints"][i, j] for j, name in enumerate(STATE_NAMES)}) for i in range(2)]
    step = metadata["step"]
    frames, observed = prepare_history(*frames, previous_step=step-1, current_step=step)
    trace = read(reference)
    query = trace["trace"][0]["query"]
    if (metadata["binding"] != spec["parent_run"] or observed != metadata["input_sha256"]
            or query["step"] != step or trace["cut_sha256"] != spec["members"]["CASE_1_CUT.npz"]["sha256"]):
        raise ValueError("archived observation history or first query differs")
    expected = query["raw_sha256"]
    seed = query["seed"]
    result = dict(torch=str(torch.__version__), cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
                  seed=seed, input_sha256=observed, expected_raw_sha256=expected,
                  load_seconds=time.perf_counter()-setup_started, queries=[])

    def record():
        temporary = out.with_suffix(".part")
        write(temporary, result)
        temporary.replace(out)

    def measure(mode, repeat):
        torch.backends.cudnn.benchmark = mode == "cudnn_benchmark"
        generator = torch.Generator(device=policy.device).manual_seed(seed)
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.inference_mode():
            condition = _conditioning(policy.model, policy.pre, policy.features, frames, policy.device)
            torch.cuda.synchronize()
            encoded = time.perf_counter()
            raw = policy.model.conditional_sample(batch_size=1, global_cond=condition, generator=generator, noise=None)
            torch.cuda.synchronize()
            sampled = time.perf_counter()
            post = policy.post(raw)
            if isinstance(post, dict):
                post = post["action"]
            actions = post[0].detach().cpu().numpy()
        if actions.shape != (16, 2) or actions.dtype != np.float32 or not np.isfinite(actions).all():
            raise ValueError("DDIM25 physical action output differs in shape or dtype")
        finish = time.perf_counter()
        digest = sha256(np.ascontiguousarray(actions).tobytes()).hexdigest()
        return actions, dict(mode=mode, cudnn_benchmark=mode == "cudnn_benchmark",
                             repeat=repeat, raw_sha256=digest, exact_B01=digest == expected,
                             encode_s=encoded-start, sample_s=sampled-encoded,
                             post_s=finish-sampled, total_s=finish-start)

    record()
    candidate = spec.get("candidate", "cudnn_benchmark")
    if candidate == "graph_parity":
        compare_unet_graph(torch, policy, measure, result, record)
        return
    if candidate == "graph_layout":
        check_graph_layout(torch, policy, measure, result, record)
        return
    for mode in ("baseline", candidate):
        if mode == "cuda_graph":
            install_unet_graph(torch, policy.model, result)
        for repeat in range(4):
            _, evidence = measure(mode, repeat)
            result["queries"].append(evidence)
            record()
            if not result["queries"][-1]["exact_B01"]:
                return


def cloud_job(spec):
    from a02_cloud_native import digest, exact_file
    from a02_cloud_runtime import setup

    working = Path("/kaggle/working")
    receipt = working / spec["result"]
    detail = working / "PROFILE_QUERIES.json"
    start = time.monotonic()
    phase = "source"
    state = dict(profile_id=spec["profile_id"], status="DDIM25_PROFILE_NOT_CONFIRMED",
                 automatic_replay=False, controls=0, physics_steps=0, optimizer_updates=0)

    def deadline(*_):
        raise TimeoutError("bounded throughput probe deadline")

    signal.signal(signal.SIGALRM, deadline)
    signal.alarm(spec["active_seconds"])
    try:
        if datetime.now(timezone.utc) >= datetime.fromisoformat(spec["latest_compute_start_utc"]):
            raise TimeoutError("Kaggle start window elapsed")
        archives = list(Path("/kaggle/input").rglob("AB_B_B01_NATIVE.tar"))
        archive, = archives
        if (archive.stat().st_size, digest(archive)) != (spec["parent_archive"]["bytes"], spec["parent_archive"]["sha256"]):
            raise ValueError("B01 mounted archive differs")
        with tempfile.TemporaryDirectory(prefix="ab-b-ddim-profile-", dir=working) as directory:
            scratch = Path(directory)
            with tarfile.open(archive, "r:") as body:
                for name, pin in spec["members"].items():
                    member = body.getmember(name)
                    if not member.isfile() or member.size != pin["bytes"]:
                        raise ValueError("B01 member size differs")
                    contents = body.extractfile(member).read(pin["bytes"]+1)
                    if (len(contents), sha256(contents).hexdigest()) != (pin["bytes"], pin["sha256"]):
                        raise ValueError("B01 member digest differs")
                    (scratch / name).write_bytes(contents)
            phase = "setup"
            python, env, _, manifest, _ = setup(spec, scratch)
            heads = exact_file(Path("/kaggle/input"), "AB_A_FTE_MANIFEST.json", spec["heads_manifest_sha256"])
            state["setup_elapsed_s"] = time.monotonic()-start
            phase = "profile"
            spec_path = scratch / "SPEC.json"
            write(spec_path, {key: value for key, value in spec.items() if key != "native_lock_function"})
            child = ("import runpy,sys;sys.path.insert(0,sys.argv.pop(1));"
                     "runpy.run_module('ab_b.profile_child',run_name='__main__')")
            cmd = [str(python), "-I", "-B", "-c", child, str(profile_sources), str(spec_path),
                   str(scratch / "CASE_1_CUT.npz"), str(scratch / "CASE_1_REFERENCE.json"),
                   str(manifest.parent), str(heads.parent), str(detail)]
            subprocess.run(cmd, check=True, env=env,
                           timeout=max(1, spec["active_seconds"]-(time.monotonic()-start)))
            profile = read(detail)
            state["profile"] = profile
            state["status"] = profile.get("diagnostic_status",
                "DDIM25_QUERY_PROFILE_COMPLETE" if len(profile["queries"]) == 8
                else "DDIM25_ARCHIVED_QUERY_PARITY_MISMATCH")
    except Exception as error:
        state.update(phase=phase, error_type=type(error).__name__)
        if detail.is_file():
            state["profile"] = read(detail)
    finally:
        signal.alarm(0)
    state["elapsed_s"] = time.monotonic()-start
    write(receipt, state)


def prepare(project, target, ref=REF):
    parent = project / PARENT
    freeze, accepted = read(parent / "FREEZE.json"), read(parent / "ACCEPTANCE.json")
    publication = accepted["publication"]
    if (accepted["status"] != "B01_NATIVE_QUALIFICATION_ACCEPTED"
            or publication["uploaded"]["provider_readback"] != "FULL_BYTE_SHA256_PASS"):
        raise ValueError("accepted B01 archive required")
    pins = {row["name"]: row for row in publication["archive"]["files"]}
    candidate = {GRAPH_REF: "cuda_graph", COMPARE_REF: "graph_parity",
                 LAYOUT_REF: "graph_layout"}.get(ref, "cudnn_benchmark")
    spec = dict(freeze["spec"], profile_id=ref.split("/doastra-")[-1], candidate=candidate,
                parent_run=freeze["run_id"], parent_archive=publication["uploaded"],
                members={name: pins[name] for name in ("CASE_1_CUT.npz", "CASE_1_REFERENCE.json")},
                result=RESULT, active_seconds=ACTIVE_SECONDS,
                latest_compute_start_utc=(datetime.now(timezone.utc)+timedelta(hours=3)).isoformat())
    old = read(project / ".runtime/ab_a_cloud/ab_a_a02_native_20261110_005/SAVE_ATTEMPT.json")
    spec["native_lock_function"] = old["spec"]["native_lock_function"]
    inherited = {name: subprocess.check_output(["git", "show", f"{ENV_COMMIT}:research/ab_a/{name}"],
                                               cwd=project).decode("utf8") for name in MODULES}
    sources = {name: Path(__file__).with_name(name).read_text(encoding="utf8") for name in
               ("native_policy.py", "native_state.py", "serving.py")}
    if any(sha256(body.encode()).hexdigest() != freeze["sources_sha256"][name] for name, body in sources.items()):
        raise ValueError("B01 native serving source changed")
    sources["profile_child.py"] = (
        "import json,sys,time\nfrom hashlib import sha256\nfrom pathlib import Path\n"
        + inspect.getsource(read) + "\n" + inspect.getsource(write) + "\n"
        + inspect.getsource(capture_unet_graph) + "\n" + inspect.getsource(install_unet_graph) + "\n"
        + inspect.getsource(compare_unet_graph) + "\n" + inspect.getsource(check_graph_layout) + "\n"
        + inspect.getsource(profile_worker)
        + "\nprofile_worker(read(Path(sys.argv[1])), *(Path(item) for item in sys.argv[2:]))\n")
    code = (
        "from datetime import datetime, timezone\nfrom hashlib import sha256\n"
        "import json,signal,subprocess,sys,tarfile,tempfile,time\nfrom pathlib import Path\n"
        + inspect.getsource(read) + "\n" + inspect.getsource(write) + "\n" + inspect.getsource(cloud_job)
        + "\nwith tempfile.TemporaryDirectory(prefix='ab-b-profile-src-') as temp:\n"
        + "    profile_sources = Path(temp)\n"
        + f"    for name, text in {inherited!r}.items():\n"
        + "        (profile_sources/name).write_text(text, encoding='utf8')\n"
        + "    (profile_sources/'ab_b').mkdir()\n"
        + f"    for name, text in {sources!r}.items():\n"
        + "        (profile_sources/'ab_b'/name).write_text(text, encoding='utf8')\n"
        + "    sys.path.insert(0, str(profile_sources))\n"
        + f"    cloud_job({spec!r})\n"
    )
    compile(code, ref, "exec")
    compile(sources["profile_child.py"], "profile_child.py", "exec")
    target.mkdir(exist_ok=False)
    notebook = target / "notebook.ipynb"
    write(notebook, dict(nbformat=4, nbformat_minor=5,
                         metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
                         cells=[dict(cell_type="code", id="ab-b-ddim25-profile", execution_count=None,
                                     metadata={}, outputs=[], source=code.splitlines(True))]))
    result = dict(ref=ref, notebook=proof(notebook), parent=proof(parent / "ACCEPTANCE.json"),
                  parent_ref=PARENT_REF, parent_kernel=144225368, parent_version=1,
                  datasets=SOURCES, latest_compute_start_utc=spec["latest_compute_start_utc"],
                  lease_seconds=LEASE_SECONDS, active_seconds=ACTIVE_SECONDS,
                  maximum_teacher_queries={"graph_parity": 2, "graph_layout": 3}.get(candidate, 8),
                  maximum_teacher_nfe={"graph_parity": 104, "graph_layout": 89,
                                       "cuda_graph": 204}.get(candidate, 200),
                  candidate=candidate,
                  controls=0, optimizer_updates=0, automatic_replay=False)
    write(target / "FREEZE.json", result)
    return result


def submit(project, target, ref=REF):
    from research.b1_remaining_kaggle_20261025.batch_bridge import targeted_absence
    from research.b1_remaining_kaggle_20261025.dataset_transport import metadata
    from research.b1_remaining_kaggle_20261025.reference_dispatch import single_save_transport
    from research.kaggle_adapter_20261024.account import authenticated_api, normalized_quota
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest, ApiSaveKernelRequest, KernelExecutionType

    frozen = read(target / "FREEZE.json")
    notebook = target / "notebook.ipynb"
    if any(path.exists() for path in (project / "STOP", target / "STOP", target / "SAVE_ATTEMPT.json")):
        raise RuntimeError("STOP or existing exact profile Save intent")
    if (frozen["ref"] != ref or frozen["notebook"] != proof(notebook) or frozen["datasets"] != SOURCES
            or frozen["parent"] != proof(project / PARENT / "ACCEPTANCE.json")
            or datetime.now(timezone.utc) >= datetime.fromisoformat(frozen["latest_compute_start_utc"])):
        raise ValueError("frozen throughput notebook or start window differs")
    api = authenticated_api()
    request = ApiGetKernelRequest()
    request.user_name, request.kernel_slug = PARENT_REF.split("/")
    with api.build_kaggle_client() as client:
        service = client.kernels.kernels_api_client
        parent = service.get_kernel(request).metadata
        if (parent.ref, parent.id, parent.current_version_number, parent.is_private) != (PARENT_REF, 144225368, 1, True):
            raise ValueError("exact private B01 mount differs")
        quota = normalized_quota(service.get_accelerator_quota_statistics())["gpuQuota"]
    total, used, reserved = [float(quota[key].removesuffix("s")) for key in
                             ("totalTimeAllowed", "timeUsed", "timeReserved")]
    if quota.get("isPayToScaleEnabled") is True or total-used-reserved < LEASE_SECONDS:
        raise ValueError("free GPU quota insufficient")
    for source in SOURCES:
        slug, version = source.rsplit("/", 1)
        if metadata(api, slug) != {"private": True, "version": int(version)}:
            raise ValueError("profile private dataset identity differs")
    absence = targeted_absence(api, ref, {"ref": PARENT_REF})
    write(target / "SAVE_ATTEMPT.json", dict(ref=ref, notebook=frozen["notebook"], absence=absence,
                                             observed_at=datetime.now(timezone.utc).isoformat(),
                                             quota=quota, automatic_replay=False))
    value = ApiSaveKernelRequest()
    value.slug, value.new_title = ref, ref.split("/")[1]
    value.text = notebook.read_text(encoding="utf8")
    value.language, value.kernel_type, value.is_private = "python", "notebook", True
    value.enable_gpu, value.enable_tpu, value.enable_internet = True, False, False
    value.machine_shape, value.session_timeout_seconds = "NvidiaTeslaT4", LEASE_SECONDS
    value.kernel_execution_type = KernelExecutionType.SAVE_AND_RUN_ALL
    value.dataset_data_sources = SOURCES
    value.kernel_data_sources = [PARENT_REF]
    with api.build_kaggle_client() as client, single_save_transport(client):
        saved = client.kernels.kernels_api_client.save_kernel(value).to_dict()
    write(target / "SAVE_RESPONSE.json", saved)
    if saved["ref"].removeprefix("/code/").lstrip("/") != ref or saved["versionNumber"] != 1:
        raise ValueError("reconcile exact profiling Save")
    return {name: saved[name] for name in ("ref", "kernelId", "versionNumber")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("prepare", "submit"))
    parser.add_argument("--project-root", type=Path, required=True)
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--cuda-graph", action="store_true")
    variants.add_argument("--compare-graph", action="store_true")
    variants.add_argument("--check-graph-layout", action="store_true")
    args = parser.parse_args()
    project = args.project_root.resolve(strict=True)
    sys.path.insert(0, str(project))
    try:
        action = prepare if args.operation == "prepare" else submit
        target, ref = ((LAYOUT_TARGET, LAYOUT_REF) if args.check_graph_layout else
                       (COMPARE_TARGET, COMPARE_REF) if args.compare_graph else
                       (GRAPH_TARGET, GRAPH_REF) if args.cuda_graph else (TARGET, REF))
        print(json.dumps(action(project, project / target, ref), indent=2))
    except Exception as error:
        raise SystemExit(f"Throughput probe {args.operation} stopped ({type(error).__name__}).") from None
