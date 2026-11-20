"""Read exact accepted inputs in RAM and call the already qualified local CPU runtime."""
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import audit
from audit_handback_amplification import trace
import opposite
import operate


HERE = Path(__file__).resolve().parent
NATIVE = operate.WORK.parent / "local_visual_reset_qualification_001"
RUN = operate.WORK.parent / "near_goal_cpu_prefix_001"
WORKTREE = HERE.parents[3]


def wsl_path(path):
    path = path.resolve(strict=True)
    assert path.drive.upper() == "C:" and path.is_relative_to(operate.ROOT)
    return "/mnt/c/" + path.as_posix()[3:]


def main():
    base = operate.base
    opposite.select_attempt(3)
    old = opposite.load()
    operate.parent.prior.fit.admitted()
    assert not RUN.exists()
    qualified = base.read(operate.parent.HERE / "QUALIFICATION_AUDIT_001.json")
    assert qualified["status"] == "NEAR_GOAL_REPLAY_RESTORE_AND_QUERY_VERIFIED"
    assert all(old["snapshot_archive"][k] == qualified["archive"][k] for k in ("bytes", "sha256"))
    s = operate.WORK / "shard_01"
    accepted = base.read(s / "ARCHIVE_ACCEPTANCE.json")
    compact_path = s / "drive_relay/AB_B_B02A_RESULT.json"
    compact = base.read(compact_path)
    audit_path = HERE / "AUDIT_001.json"
    verified = base.read(audit_path)
    assert verified["status"] == "SIBLING_BLOCK_ALL_THREE_PAIRS_VERIFIED"
    assert verified["archive"] == accepted["uploaded"] and verified["compute"] == accepted["compute"]
    assert accepted["compact_result"] == base.proof(compact_path)
    assert accepted["provider_readback"] == qualified["archive"]["provider_readback"] == "FULL_BYTE_SHA256_PASS"
    sys.path.append(str(operate.ROOT / ".runtime/kaggle_adapter_20261024/venv/Lib/site-packages"))
    source = dict(compute=accepted["compute"], archive=accepted["uploaded"])
    members = audit.pinned_members(audit.fetch(source, 16*1024**2), compact["archive"]["members"])
    cases = []
    for case, q in zip(old["cases"], qualified["cases"], strict=True):
        assert case["id"] == q["id"] and case["snapshot"] == q["snapshot"]
        blocks, expected = {}, {}
        for arm, pin in zip(("ORIGINAL", "SIBLING_BLOCK"), case["queries"], strict=True):
            rows = trace(members[f"{case['id']}_{arm}_TRACE.jsonl.gz"])
            assert rows[0]["kind"] == "cut" and rows[0]["step"] == case["cut_control"]
            assert rows[0]["integration_sha256"] == q["integration_sha256"]
            assert rows[0]["history_sha256"] == q["history_sha256"]
            first = next(row for row in rows if row["kind"] == "query")
            assert first["raw_sha256"] == pin["block_sha256"] and first["step"] == case["cut_control"]
            blocks[arm] = first["raw"]
            expected[arm] = [row for row in rows if row["kind"] == "control"][:6]
            assert len(expected[arm]) == 6
        inherited = {key: case[key] for key in ("id","cut_control","snapshot","snapshot_binding","opposite_delta_sha256")}
        cases.append(dict(inherited, blocks=blocks, expected=expected, history_sha256=q["history_sha256"],
                          integration_sha256=q["integration_sha256"]))
    native = base.read(NATIVE / "PREPARED_001.json")
    renderer = base.read(NATIVE / "RESET_RESULT_001.json")["renderer"]
    assert native["library_sha256"] == old["mujoco_library_sha256"]
    assert all(native["scene"][name] == pin for name,pin in old["so100_files"].items())
    programs = {path.relative_to(WORKTREE).as_posix(): base.proof(path)["sha256"] for path in
                (HERE/"cpu_prefix_worker.py", HERE/"cpu_prefix_local.py",
                 HERE.parent/"local_visual_reset_qualification/probe_reset.py",
                 WORKTREE/"research/ab_b/native_state.py", WORKTREE/"research/ab_b/serving.py")}
    frozen = dict(schema="ab-b-local-cpu-reflected-prefix-v1", frozen_utc=datetime.now(timezone.utc).isoformat(),
                  scientific_scope=base.proof(HERE/"CPU_PREFIX_PLAN.md"), programs=programs,
                  gpu_contract=old["contract_id"], gpu_comparison_executed=False, audit=base.proof(audit_path),
                  source=source, snapshot_archive=qualified["archive"], snapshot_compute=qualified["compute"],
                  cases=cases, scene=old["so100_files"], library_sha256=native["library_sha256"],
                  renderer=renderer, action_bounds_m=old["action_bounds_m"],
                  limits=dict(restores=9,controls=54,physics_steps=2700,resets=0,model_queries=0,
                              optimizer_updates=0,active_seconds=120))
    frozen["contract"] = sha256(opposite.payload(frozen)).hexdigest()
    wrapped = dict(compute=qualified["compute"], archive=qualified["archive"])
    raw = audit.fetch(wrapped, 32*1024**2)
    operate.parent.prior.fit.admitted()
    RUN.mkdir()
    base.write(RUN/"CONTRACT.json", frozen)
    native_python = wsl_path(NATIVE/"python")
    command = ["wsl.exe","-d","Ubuntu-24.04","--exec","env",
               f"PYTHONHOME={native_python}",f"LD_LIBRARY_PATH={native_python}/lib",
               "MUJOCO_GL=egl","LIBGL_ALWAYS_SOFTWARE=1","EGL_PLATFORM=surfaceless",
               "LP_NUM_THREADS=2","OMP_NUM_THREADS=2","OPENBLAS_NUM_THREADS=2",
               f"{native_python}/bin/python3.13","-I","-B",
               wsl_path(HERE/"cpu_prefix_worker.py"),wsl_path(RUN)]
    worker = subprocess.run(command,input=raw,capture_output=True,timeout=140)
    print(worker.stdout.decode("utf-8", errors="replace"))
    if worker.returncode:
        print(worker.stderr.decode("utf-8", errors="replace")[-1800:])
    raise SystemExit(worker.returncode)


if __name__ == "__main__":
    main()
