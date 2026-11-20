"""Restore the original Colab runtime for the prefix or full reflected comparison."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from native_assets import prepare_inputs, file_proof


FORMAL_PACKET = "FORMAL_THREE_CASE_COLAB_PACKET"
FORMAL_COMPLETE = "COLAB_REFLECTED_THREE_CASES_EXECUTED"
CAUSAL_PACKET = "COLAB_CAUSAL_PREFIX_PACKET"
CAUSAL_COMPLETE = "TWO_RECOVERY_HEADS_CAUSAL_PREFIX_VERIFIED"
PROFILE_PACKET = "COLAB_RENDER_PROFILE_PACKET"
PROFILE_COMPLETE = "COLAB_EXACT_RENDER_PROFILES_COMPLETE"
PILOT_PACKET = "COLAB_CONDITIONAL_PILOT_PACKET"
PILOT_COMPLETE = "COLAB_CONDITIONAL_ROOT_COMPLETE"


def _write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, allow_nan=False)
        stream.write("\n")


def _compare(output, packet, formal=False):
    result = json.loads((output / "SHARD_RESULT.json").read_bytes())
    spec = packet["runtime"]
    assert result["contract_id"] == spec["contract_id"]
    assert result["pending"] is result["failure"] is None
    if formal:
        assert result["status"] in ("COMPLETE", "INCOMPLETE")
        counts = result["counts"]
        assert set(counts) == set(spec["limits"])
        assert all(type(value) is int and 0 <= value <= spec["limits"][key]
                   for key, value in counts.items())
        outcomes = {"SUCCESS", "TIMEOUT", "ACTION_OUT_OF_ENVELOPE"}
    else:
        assert result["status"] == "PREFIXES_EXECUTED_AWAITING_HASH_COMPARISON"
        assert result["counts"] == spec["limits"]
        outcomes = {"PREFIX_EXECUTED"}
    verified = []
    for case, trial in zip(spec["cases"], result["trials"], strict=True):
        case_id = case["id"]
        assert trial["case"] == case_id and trial["status"] in outcomes
        name = case_id + "_OPPOSITE_DELTA_TRACE.jsonl"
        records = list(map(json.loads, (output / name).read_text(encoding="utf-8").splitlines()))
        assert records[0]["step"] == case["cut_control"]
        assert {key: records[0][key] for key in ("history_sha256", "integration_sha256")} == packet["original_cuts"][case_id]
        assert records[1]["raw_sha256"] == case["opposite_delta_sha256"]
        expected = packet["cpu_prefixes"][case_id]
        actual = [row for row in records if row["kind"] == "control"]
        assert len(expected) == 6
        if formal:
            assert len(actual) == trial["controls"] >= 6
            assert records[-1]["kind"] == "terminal" and records[-1]["status"] == trial["status"]
        else:
            assert len(actual) == 6
        for ref, row in zip(expected, actual[:6], strict=True):
            assert all(row[key] == ref[key] for key in ref if key not in ("dxy_m", "yaw_deg"))
            assert abs(row["dxy_m"] - ref["dxy_m"]) <= 1e-12
            assert abs(row["yaw_deg"] - ref["yaw_deg"]) <= 1e-10
        row = dict(case=case_id, exact_controls=6, trace=file_proof(output / name))
        if formal:
            row.update(outcome=trial["status"], controls=trial["controls"],
                       absolute_terminal_control=records[-1]["absolute_step"])
        verified.append(row)
    if formal:
        valid = all(row["outcome"] in ("SUCCESS", "TIMEOUT") for row in verified)
        successes = sum(row["outcome"] == "SUCCESS" for row in verified) if valid else None
        assert result["status"] == ("COMPLETE" if valid else "INCOMPLETE")
        assert result["opposite_successes"] == successes
        return dict(status=FORMAL_COMPLETE if valid else "COLAB_REFLECTED_COMPARISON_INCOMPLETE",
                    cases=verified, counts=result["counts"], native_result=result, opposite_successes=successes)
    return dict(status="COLAB_NATIVE_PREFIXES_EXACT", cases=verified, counts=result["counts"],
                native_result=result)


def _verify_scene(sources, scene, spec):
    from a02_cloud_native import exact_file

    heads = exact_file(sources, "AB_A_FTE_MANIFEST.json", spec["heads_manifest_sha256"])
    for name, pin in spec["so100_files"].items():
        if file_proof(scene / name) != pin:
            raise ValueError("Native scene byte identity differs")
    return heads.parent


def _causal_result(output, spec):
    detail = json.loads((output / "SHARD_RESULT.json").read_bytes())
    assert detail["contract_id"] == spec["contract_id"]
    assert detail["status"] == CAUSAL_COMPLETE and detail["counts"] == spec["limits"]
    assert detail["failure"] is detail["pending"] is None
    assert len(detail["head_witnesses"]) == 2
    assert [(case["case"], case["cut"]) for case in detail["cases"]] == [
        (case["id"], case["cut_control"]) for case in spec["cases"]]
    assert all(len(case["prefix_comparisons"]) == 2 for case in detail["cases"])
    return dict(status=CAUSAL_COMPLETE, cases=detail["cases"], counts=detail["counts"], native_result=detail)


def _pilot_result(output, spec):
    detail = json.loads((output / "PILOT_ROOT_RESULT.json").read_bytes())
    assert detail["contract_id"] == spec["contract_id"] and detail["root"] == spec["root"]
    assert set(detail["counts"]) == set(spec["limits"])
    assert all(0 <= count <= spec["limits"][key] for key, count in detail["counts"].items())
    success = detail["status"] == "COMPLETE"
    return dict(status=PILOT_COMPLETE if success else "COLAB_CONDITIONAL_ROOT_INCOMPLETE",
                cases=[detail["root"]["id"]], counts=detail["counts"])


def _profile(config, packet, sandbox, output, command, args, env, deadline, setup_seconds, restore_seconds):
    spec = packet["runtime"]
    variants = packet["thread_variants"]
    assert variants == [["default", None], ["two", 2], ["four", 4]]
    assert packet["total_limits"] == {key: value*len(variants) for key, value in spec["limits"].items()}
    assert packet["total_limits"] == config["operation_caps"]
    output.mkdir()
    cases = []
    hosts = {name: Path(name).read_text(encoding="ascii").strip()
             for name in ("/sys/fs/cgroup/cpu.max", "/sys/fs/cgroup/cpu/cpu.cfs_quota_us",
                          "/sys/fs/cgroup/cpu/cpu.cfs_period_us") if Path(name).is_file()}
    _write(output / "HOST_CPU.json", dict(logical_cpu_count=os.cpu_count(),
                                         available_cpu_count=len(os.sched_getaffinity(0)), cgroup=hosts))
    for label, threads in variants:
        target = sandbox / ("profile_" + label)
        variant_env = dict(env)
        variant_env.pop("LP_NUM_THREADS", None)
        if threads is not None:
            variant_env["LP_NUM_THREADS"] = str(threads)
        remaining = deadline - time.monotonic()
        if remaining < 210:
            raise TimeoutError("The next timing replica does not fit in the remaining native budget")
        start = time.monotonic()
        try:
            subprocess.run(command+[str(target)]+args+[str(deadline)], env=variant_env, cwd=sandbox,
                           check=True, timeout=min(380, remaining))
            wall = time.monotonic()-start
            result = _causal_result(target, spec)
        finally:
            if target.is_dir():
                for path in target.glob("*.json*"):
                    path.rename(output / (label + "__" + path.name))
        summary = dict(configuration=label, threads=threads, seconds=wall, counts=result["counts"])
        cases.append(summary)
        wrapper = dict(result, source_restore_seconds=restore_seconds, staged_seconds=setup_seconds,
                       isolated_subprocess_seconds=wall, elapsed_seconds=setup_seconds+wall)
        _write(output / (label + "__RESULT.json"), wrapper)
    return dict(status=PROFILE_COMPLETE, cases=cases, counts=packet["total_limits"])


def relocated_source(source, inputs):
    prior = "/kaggle/input"
    target = inputs.as_posix()
    if not inputs.is_absolute() or target in source or prior in target:
        raise ValueError("Ambiguous original input locator")
    relocated = source.replace(prior, target)
    if relocated.replace(target, prior) != source:
        raise ValueError("Changes outside the original input locator")
    return relocated


def run(config, private, packet, sandbox):
    started = time.monotonic()
    if sys.version_info[:2] != (3, 13) or shutil.disk_usage("/content").free < config["scratch_min_bytes"]:
        raise RuntimeError("Original cp313 wheelhouse or scratch-space requirement unsatisfied")
    deadline = time.monotonic() + config["stop_new_work_epoch"] - time.time()
    inputs, witness = prepare_inputs(config, private, sandbox, config["stop_new_work_epoch"])
    source_restore_seconds = time.monotonic() - started
    _write(sandbox / "INPUT_WITNESS.json", witness)
    source_root, scratch, output = [sandbox / name for name in ("source", "scratch", "output")]
    source_root.mkdir()
    (source_root / "ab_b").mkdir()
    scratch.mkdir()
    for name, text in packet["setup"].items():
        (source_root / name).write_text(relocated_source(text, inputs), encoding="utf-8")
    for name, text in packet["programs"].items():
        (source_root / "ab_b" / name).write_text(relocated_source(text, inputs), encoding="utf-8")
    sys.path.insert(0, str(source_root))
    from a02_cloud_runtime import setup

    spec = packet["runtime"]
    formal = packet["status"] == FORMAL_PACKET
    causal = packet["status"] == CAUSAL_PACKET
    profiling = packet["status"] == PROFILE_PACKET
    pilot = packet["status"] == PILOT_PACKET
    if formal or causal or profiling:
        assert spec["shards"][0]["active_seconds"] == config["native_active_seconds"]
    python, env, scene, teacher, _ = setup(spec, scratch)
    heads = _verify_scene(inputs, scene, spec)
    icd = scratch / "mesa_egl.json"
    mesa = "/usr/lib/x86_64-linux-gnu/libEGL_mesa.so.0"
    if not Path(mesa).is_file():
        raise FileNotFoundError("Original Mesa EGL vendor library is unavailable")
    _write(icd, dict(file_format_version="1.0.0", ICD=dict(library_path=mesa)))
    env["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(icd)
    runtime = scratch / "CONTRACT.json"
    _write(runtime, {k: v for k, v in spec.items() if k != "native_lock_function"})
    staged_seconds = time.monotonic() - started
    if formal or causal or profiling:
        deadline = min(deadline, time.monotonic() + config["native_active_seconds"])
    if pilot:
        allocation = spec["shards"][0]["active_seconds"]
        deadline = min(deadline, started + allocation)
        threads = spec["admission"]["render_threads"]
        env.pop("LP_NUM_THREADS", None)
        if threads is not None:
            env["LP_NUM_THREADS"] = str(threads)
    code = ("import runpy,sys;sys.path.insert(0,sys.argv.pop(1));"
            "runpy.run_module('ab_b.near_goal_intervention',run_name='__main__')")
    command = [str(python), "-I", "-B", "-c", code, str(source_root), str(runtime)]
    args = [str(scene / "environment/src"), str(scene / "environment/model/human_env.xml"),
            str(teacher.parent), str(heads)]
    remaining = deadline - time.monotonic()
    if remaining < (config["native_active_seconds"] - 1 if formal or causal or profiling else 90):
        raise TimeoutError("No time for the frozen native computation")
    if profiling:
        result = _profile(config, packet, sandbox, output, command, args, env, deadline, staged_seconds, source_restore_seconds)
    elif pilot:
        expected_native = config["projected_root_seconds"] - config["setup_including_native_seconds"]
        if remaining < expected_native + 35:
            raise TimeoutError("Opened-case estimate no longer fits after staging these inputs")
        subprocess.run(command+[str(output)]+args+[str(deadline-20)], check=True, env=env, cwd=sandbox, timeout=remaining)
        result = _pilot_result(output, spec)
    else:
        subprocess.run(command+[str(output)]+args+[str(deadline)], check=True, env=env, cwd=sandbox, timeout=remaining)
        result = _causal_result(output, spec) if causal else _compare(output, packet, formal=formal)
    if causal:
        result["source_restore_seconds"] = source_restore_seconds
        result["staged_seconds"] = staged_seconds
        result["isolated_subprocess_seconds"] = time.monotonic() - started - staged_seconds
    _write(sandbox / "RESULT.json", dict(result, elapsed_seconds=time.monotonic() - started))
    return result
