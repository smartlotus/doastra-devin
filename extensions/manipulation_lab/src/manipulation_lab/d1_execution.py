"""D1 execution-path primitives, revision r2 (Stage04 C01b).

Plumbing only. The reviewed scientific predicate - rule v3 windows, its
thresholds and the home primary gate - lives in :mod:`manipulation_lab.adjudication`
and is imported here, never restated. Every function takes an explicit task root
so CPU tests run in isolated directories, and nothing in this module imports torch
or opens a GPU/render context.
"""
import dataclasses
import json
import math
import re
from pathlib import Path

from . import adjudication as adj
from .runtime import Blocked
from .storage import ROOT, digest, read_json

POOL_PATTERN = re.compile(r"d1_pool[1-9][0-9]*\Z")
DIAG_DIRECTORY = "TEACHER_DIAG_seed{seed}.json"
DIAG_PAYLOAD = "TEACHER_DIAGNOSTICS.json"
DIAG_SCHEMA = "learning-repair-teacher-diagnostics-v1"
FINAL_STEP = 10000
SCREEN_STEP = 1000
SECOND_WINDOW_STEP = 2000

# Transcribed from plans/20260928_d1_deepline/D1_PREREGISTRATION.md section 2
# ("goal_position_v1 / dim128 / batch4 / lr1e-4 / chunk16 / 10000u / max_seconds 2700",
# uniform sampling, research purpose, shared-project resources).
# tests/test_d1_execution_r2.py pins these against the frozen candidate configs,
# so a recipe edit and a constant edit cannot drift apart silently.
FROZEN_TRAIN_RECIPE = {"updates": FINAL_STEP, "max_seconds": 2700, "purpose": "research",
                       "resource_scope": "shared_project", "sampling_mode": "uniform",
                       "task_reference": "goal_position_v1", "device": "cuda",
                       "dim_model": 128, "batch_size": 4, "learning_rate": 0.0001,
                       "chunk_size": 16}

COMPLETE = "complete"
PAUSED = "paused"
TECHNICAL_EXIT = "technical_exit"
RESOURCE_BLOCKED = "resource_blocked"

DISPOSITION_DELIVERED = "delivered"
DISPOSITION_DISCARD = "screened_discard"
DISPOSITION_WINDOW_UNKNOWN = "window_unknown"
DISPOSITION_TECHNICAL_EXIT = TECHNICAL_EXIT
DISPOSITION_RESOURCE_BLOCKED = RESOURCE_BLOCKED
DISPOSITION_OPERATOR_PAUSED = "operator_paused"
DISPOSITION_NOT_STARTED = "not_started"
SCIENTIFIC_DISPOSITIONS = {DISPOSITION_DELIVERED, DISPOSITION_DISCARD}
ATTRITION_DISPOSITIONS = {DISPOSITION_WINDOW_UNKNOWN, DISPOSITION_TECHNICAL_EXIT,
                          DISPOSITION_RESOURCE_BLOCKED, DISPOSITION_OPERATOR_PAUSED,
                          DISPOSITION_NOT_STARTED}

# runtime.preflight renders these refusals before a worker reserves any resource.
RESOURCE_BLOCK_MARKERS = ("Cannot establish exclusive GPU/render ownership",
                          "Another compute process is listed by nvidia-smi",
                          "Main project STOP/lock exists",
                          "Manipulation-lab requires an idle GPU compute window",
                          "Lab worker lock exists")


class ExecutionContractError(ValueError):
    """A static execution contract is violated; no candidate attempt may be reserved."""


class OutcomeIncomplete(ExecutionContractError):
    """Task-outcome evidence is absent or partial; it must never be read as zero successes."""


def _repeated_prefix(name):
    return "d1_d1_" in name


def candidate_paths(pool_name, seed, *, config_suffix="20260928_001", run_suffix="20260928_002",
                    stage_rel="reports/d1_deepline_20260928"):
    """Resolve one candidate's config/run/evaluation/diagnostic paths from one template.

    ``config_suffix`` keeps pointing at the frozen recipe inputs; ``run_suffix`` is the
    execution identity, so a technical replacement group never reuses a consumed run name.
    """
    if not POOL_PATTERN.match(pool_name):
        raise ExecutionContractError(
            f"Unregistered pool name {pool_name!r}: expected {POOL_PATTERN.pattern}")
    seed = int(seed)
    if seed < 1:
        raise ExecutionContractError(f"Non-positive candidate seed {seed}")
    stem = f"{pool_name}_seed{seed}_{run_suffix}"
    diag_rel = f"{stage_rel}/{pool_name}/{DIAG_DIRECTORY.format(seed=seed)}"
    paths = {"seed": seed, "pool": pool_name,
             "config_rel": f"configs/{pool_name}_seed{seed}_{config_suffix}.json",
             "train_rel": f"runs/training/{stem}",
             "eval_rel": f"runs/evaluation/{stem}_home",
             "checkpoint_rel": f"runs/training/{stem}/checkpoints/step_{FINAL_STEP:06d}",
             "screen_checkpoint_rel": f"runs/training/{stem}/checkpoints/step_{SCREEN_STEP:06d}",
             "pool_dir_rel": f"{stage_rel}/{pool_name}",
             "diag_dir_rel": diag_rel,
             "diag_payload_rel": f"{diag_rel}/{DIAG_PAYLOAD}"}
    doubled = [key for key, value in paths.items() if isinstance(value, str) and _repeated_prefix(value)]
    if doubled:
        raise ExecutionContractError(
            f"Repeated d1_ pool prefix in {','.join(sorted(doubled))} for pool {pool_name}; "
            "pool names already carry the prefix")
    return paths


def preflight_candidate(lab_root, paths, *, dataset_rel, home_seeds):
    """Validate every static input for one candidate before an attempt is reserved.

    Returns a sorted tuple of problems; empty means the attempt may be reserved.
    """
    lab_root = Path(lab_root)
    problems = []
    from .learning import TrainSpec
    allowed = {field.name for field in dataclasses.fields(TrainSpec)}
    config_path = lab_root / paths["config_rel"]
    if not config_path.is_file():
        problems.append(f"config_missing:{paths['config_rel']}")
    else:
        try:
            raw = read_json(config_path)
        except (ValueError, OSError) as exc:
            problems.append(f"config_unreadable:{type(exc).__name__}")
            raw = None
        if isinstance(raw, dict):
            unknown = sorted(set(raw) - allowed)
            if unknown:
                problems.append("config_unknown_keys:" + ",".join(unknown))
            try:
                spec = TrainSpec(**raw)
            except (TypeError, ValueError) as exc:
                problems.append(f"config_invalid:{exc}")
                spec = None
            if spec is not None:
                if spec.seed != paths["seed"]:
                    problems.append(f"seed_binding:{spec.seed}!={paths['seed']}")
                for key, expected in sorted(FROZEN_TRAIN_RECIPE.items()):
                    if getattr(spec, key) != expected:
                        problems.append(f"recipe_drift:{key}={getattr(spec, key)}!={expected}")
                for step in (SCREEN_STEP, SECOND_WINDOW_STEP, FINAL_STEP):
                    if step % spec.checkpoint_every:
                        problems.append(f"checkpoint_grid:{step}%{spec.checkpoint_every}")
        else:
            problems.append(f"config_not_an_object:{type(raw).__name__}")
    dataset_path = lab_root / dataset_rel
    if not dataset_path.is_dir():
        problems.append(f"dataset_missing:{dataset_rel}")
    if len(set(home_seeds)) != len(home_seeds) or not home_seeds:
        problems.append(f"home_seeds_malformed:{list(home_seeds)}")
    for rel in (paths["config_rel"], paths["train_rel"], paths["eval_rel"]):
        if _repeated_prefix(rel):
            problems.append(f"repeated_prefix:{rel}")
    target = lab_root / paths["train_rel"]
    if (target / "manifest.json").exists():
        problems.append(f"run_identity_in_use:{paths['train_rel']}")
    return tuple(sorted(problems))


def stage_outcome(stage, *, returncode, stderr, artifacts_ok, pause_is_final):
    """Propagate one subprocess result into a candidate disposition.

    ``pause_is_final`` is True where the stage must reach its target step, so a PAUSED
    exit (code 3) is a real failure there; during ``--pause-after`` screening it is the
    designed outcome. A resource block that kept the stage from starting consumes no
    attempt, so the candidate stays unreserved. Completion requires the artifact, not
    just a zero exit code.
    """
    stderr = stderr or ""
    blocked = [marker for marker in RESOURCE_BLOCK_MARKERS if marker in stderr]
    if blocked and returncode not in (0, 3):
        return {"stage": stage, "status": RESOURCE_BLOCKED, "returncode": returncode,
                "attempt_consumed": False, "reason": blocked[0], "artifacts_ok": bool(artifacts_ok)}
    if returncode == 0 and artifacts_ok:
        return {"stage": stage, "status": COMPLETE, "returncode": 0, "attempt_consumed": True,
                "reason": None, "artifacts_ok": True}
    if returncode == 3:
        status = PAUSED if pause_is_final else COMPLETE
        return {"stage": stage, "status": status, "returncode": 3, "attempt_consumed": True,
                "reason": "paused_before_target" if status == PAUSED else "pause_after_reached",
                "artifacts_ok": bool(artifacts_ok)}
    reason = "artifacts_absent" if returncode == 0 else "nonzero_exit"
    return {"stage": stage, "status": TECHNICAL_EXIT, "returncode": returncode,
            "attempt_consumed": True, "reason": reason, "artifacts_ok": bool(artifacts_ok)}


def read_dx_gate(lab_root, paths, *, verifier=None):
    """Read the validation dx gate from the pool-scoped diagnostic directory.

    The writer argument and this reader both come from :func:`candidate_paths`, so a
    diagnostic produced for another pool or run cannot land on this candidate's gate.
    """
    payload = Path(lab_root) / paths["diag_payload_rel"]
    if not payload.is_file():
        return {"status": "pending_analysis", "gate": None, "reason": "diagnostics_absent",
                "path": paths["diag_payload_rel"]}
    doc = read_json(payload)
    checks = []
    if doc.get("schema_version") != DIAG_SCHEMA:
        checks.append(f"schema:{doc.get('schema_version')}")
    if doc.get("status") != "complete":
        checks.append(f"status:{doc.get('status')}")
    partitions = set(doc.get("partitions", {}))
    if partitions != {"train", "validation"}:
        checks.append(f"partitions:{sorted(partitions)}")
    if doc.get("sampling", {}).get("test_partition_used_for_inference_or_metrics") is not False:
        checks.append("test_partition_flag")
    recorded = str(doc.get("identity", {}).get("checkpoint", "")).replace("\\", "/")
    if recorded.rstrip("/") != paths["checkpoint_rel"]:
        checks.append(f"checkpoint_identity:{recorded}")
    if checks:
        raise ExecutionContractError(
            f"Diagnostic at {paths['diag_payload_rel']} is not this candidate's: {'; '.join(checks)}")
    rows = doc["baselines_and_offset0"]["validation"]["policy_clipped"]
    dx = next((row for row in rows if row.get("axis") == "dx"), None)
    if dx is None:
        raise ExecutionContractError(f"No dx row in {paths['diag_payload_rel']}")
    amplitude, mae = dx.get("moving_amplitude_ratio"), dx.get("mae")
    return {"status": "complete", "gate": adj.dx_gate(amplitude, mae), "amplitude": amplitude,
            "mae": mae, "path": paths["diag_payload_rel"]}


def read_home_outcome(lab_root, paths, *, home_seeds, verifier=None):
    """Count home successes only from a complete, identity-bound episode set.

    Raises :class:`OutcomeIncomplete` rather than returning zeroes: a missing, partial or
    foreign evaluation is a technical condition, never a scientific 0/4 result.
    """
    if verifier is None:
        from .runner import verify_episode as verifier
    lab_root = Path(lab_root)
    run_dir = lab_root / paths["eval_rel"]
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.is_file():
        raise OutcomeIncomplete(f"evaluation manifest absent: {paths['eval_rel']}/manifest.json")
    manifest = read_json(manifest_path)
    identity = manifest.get("identity", {})
    if digest(identity) != manifest.get("identity_hash"):
        raise OutcomeIncomplete(f"evaluation manifest checksum mismatch: {paths['eval_rel']}")
    expected_seeds = [int(seed) for seed in home_seeds]
    problems = []
    if identity.get("purpose") != "research":
        problems.append(f"purpose:{identity.get('purpose')}")
    if identity.get("train_step") != FINAL_STEP:
        problems.append(f"train_step:{identity.get('train_step')}")
    recorded_checkpoint = str(identity.get("checkpoint_path", ""))
    want = str((lab_root / paths["checkpoint_rel"]).resolve())
    if Path(recorded_checkpoint).resolve() != Path(want).resolve():
        problems.append(f"checkpoint_identity:{recorded_checkpoint}")
    if manifest.get("seeds") != expected_seeds:
        problems.append(f"seeds:{manifest.get('seeds')}")
    expected_keys = {f"{job['index']:03d}" for job in manifest.get("jobs", [])}
    if expected_keys != {f"{index:03d}" for index in range(len(expected_seeds))}:
        problems.append(f"job_indices:{sorted(expected_keys)}")
    episodes_dir = run_dir / "episodes"
    actual_keys = {entry.name for entry in episodes_dir.iterdir()} if episodes_dir.is_dir() else set()
    if actual_keys != expected_keys:
        problems.append(f"episodes_present:{sorted(actual_keys)}_expected:{sorted(expected_keys)}")
    if problems:
        raise OutcomeIncomplete(f"home evaluation unusable for seed {paths['seed']}: {'; '.join(problems)}")
    per_seed = []
    for job in manifest["jobs"]:
        receipt = verifier(episodes_dir / f"{job['index']:03d}", manifest)
        if int(receipt["seed"]) != int(job["seed"]):
            raise OutcomeIncomplete(f"episode/job seed drift at index {job['index']}")
        per_seed.append({"reset_seed": int(job["seed"]), "success": bool(receipt["success"]),
                         "lifted": bool(receipt["lifted"]), "termination": receipt["termination"]})
    return {"planned": len(expected_keys), "complete": True,
            "successes": sum(row["success"] for row in per_seed),
            "lifted": sum(row["lifted"] for row in per_seed),
            "all_lifted": all(row["lifted"] for row in per_seed), "episodes": per_seed}


def probe_owner_state(token):
    """Classify a recorded lock owner: "absent" only when that PID no longer exists.

    A live PID whose creation time matches is "alive". A live PID whose creation time
    does not match is refused as ambiguous: it may be a reused number or a damaged
    record, and neither justifies deleting someone else's lock.
    """
    import psutil
    pid, created = token.get("pid"), token.get("created")
    if not isinstance(pid, int) or isinstance(pid, bool) or pid < 1:
        raise Blocked(f"Worker lock records an unusable PID: {pid!r}")
    if not isinstance(created, (int, float)) or isinstance(created, bool):
        raise Blocked(f"Worker lock records an unusable creation time: {created!r}")
    try:
        process = psutil.Process(pid)
    except psutil.NoSuchProcess:
        return "absent"
    except psutil.AccessDenied:
        raise Blocked(f"Cannot inspect worker lock owner PID {pid}")
    try:
        actual = process.create_time()
    except (psutil.AccessDenied, OSError) as exc:
        raise Blocked(f"Cannot verify worker lock owner PID {pid}: {exc}")
    if abs(actual - float(created)) < .01:
        return "alive"
    raise Blocked(f"Worker lock PID {pid} exists with a different creation time; "
                  "refusing to treat a reused or damaged identity as stale")


def reclaim_worker_lock(lab_root, run_rel, *, probe=None):
    """Archive only a lock whose owner is provably gone and whose run is this one.

    Mirrors ``runtime.archive_dead_worker_lock`` for an explicit task root: a malformed,
    unknown, live, reused-PID or foreign-run lock raises Blocked and stays on disk.
    """
    if probe is None:
        probe = probe_owner_state
    lab_root = Path(lab_root)
    lock = lab_root / ".runtime/worker.lock"
    if not lock.exists():
        return None
    try:
        token = read_json(lock)
    except (ValueError, OSError) as exc:
        raise Blocked(f"Worker lock unreadable, refusing to remove it: {lock} ({type(exc).__name__})")
    if not isinstance(token, dict) or not {"pid", "created", "run"} <= set(token):
        raise Blocked(f"Worker lock lacks PID/creation-time/run identity, refusing to remove it: {lock}")
    if str(token["run"]) != str((lab_root / run_rel).resolve()):
        raise Blocked(f"Worker lock belongs to another run ({token['run']}), refusing to remove it")
    if probe(token) != "absent":
        raise Blocked(f"Worker lock owner PID {token['pid']} is not provably gone, refusing to remove it")
    try:
        unchanged = read_json(lock) == token
    except (ValueError, OSError) as exc:
        raise Blocked(f"Worker lock changed during recovery ({type(exc).__name__}), refusing")
    if not unchanged or probe(token) != "absent":
        raise Blocked("Worker lock identity changed during recovery, refusing to remove it")
    archive_dir = lab_root / ".runtime/control/recovered_locks"
    archive_dir.mkdir(parents=True, exist_ok=True)
    archive = archive_dir / f"{digest(token)}.json"
    lock.rename(archive)
    return str(archive)


def source_digest(path):
    """Digest a source file twice: semantic bytes and raw bytes.

    This repository has core.autocrlf=true and no .gitattributes, so a checkout can rewrite every
    line ending without changing a single instruction. An execution identity must survive that,
    while a scientific input's exact bytes must remain visible when they change.
    """
    import hashlib
    data = Path(path).read_bytes()
    return {"normalized_sha256": hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest(),
            "bytes_sha256": hashlib.sha256(data).hexdigest(),
            "line_endings": "crlf" if b"\r\n" in data else "lf"}


def loss_window_rows(losses, *, start, end):
    """Return the raw window rows so adjudication can prove completeness itself.

    Step values are carried through unchanged: renumbering them into a consecutive run
    would let a short or shifted window satisfy the very check it is supposed to fail.
    """
    rows = []
    for row in losses or []:
        step, loss = row.get("step"), row.get("loss")
        if isinstance(step, int) and start <= step <= end:
            rows.append({"step": step, "loss": loss})
    return rows


OWNERSHIP_GPU = "gpu_compute_app"
OWNERSHIP_WORKER_LOCK = "lab_worker_lock"
OWNERSHIP_WORKER_COMMAND = "worker_command"
OWNERSHIP_UNREADABLE = "unreadable_process"
OWNERSHIP_ARTIFACT = "interpreter_path_artifact"
OWNERSHIP_PLATFORM_CLAIM = "project_stop_or_campaign_lock"


def command_is_worker(command):
    """Would this process be a real lab worker, judging only its arguments?

    The platform's exclusive-render scan matches keywords across the whole command line, so an
    interpreter living under a directory whose name contains "train" is counted as a research
    worker even when the process is an idle control driver. Matching starts at argv[1]: the same
    keyword set, minus the interpreter path that caused the self-blocking artifact.
    """
    from .runtime import is_observer
    parts = [str(part) for part in (command or [])]
    if len(parts) < 2 or is_observer(parts):
        return False
    arguments = " ".join(parts[1:]).lower()
    return any(token in arguments for token in ("spatial", "train", "eval", "n9", "manipulation_lab"))


def ownership_facts(*, compute_pids=(), lock=None, alive=None, process_rows=(),
                    project_stop=False, campaign_lock=False):
    """Separate processes that actually own a resource from those a keyword scan merely resembles.

    Nothing here relaxes the platform check: a worker child still faces the unchanged
    ``runtime.preflight``. This classifies *who is blocking us*, so a wait caused only by an idle
    control process is reported as a control-plane artifact instead of being paid for in sleeps.
    """
    owners, artifacts = [], []
    compute_pids = set(int(pid) for pid in compute_pids)
    for row in process_rows:
        pid = int(row.get("pid") or -1)
        command = row.get("command")
        if pid < 0:
            continue
        if not command:
            owners.append({"pid": pid, "basis": OWNERSHIP_UNREADABLE})
            continue
        if pid in compute_pids:
            owners.append({"pid": pid, "basis": OWNERSHIP_GPU})
            continue
        if lock and int(lock.get("pid", -1)) == pid:
            alive_ok = True if alive is None else bool(alive(lock))
            if alive_ok:
                owners.append({"pid": pid, "basis": OWNERSHIP_WORKER_LOCK,
                               "run": lock.get("run")})
                continue
        if command_is_worker(command):
            owners.append({"pid": pid, "basis": OWNERSHIP_WORKER_COMMAND})
            continue
        artifacts.append({"pid": pid, "basis": OWNERSHIP_ARTIFACT,
                          "interpreter": str(command[0]), "arguments": " ".join(map(str, command[1:]))[:120]})
    if project_stop or campaign_lock:
        owners.append({"pid": None, "basis": OWNERSHIP_PLATFORM_CLAIM,
                       "project_stop": bool(project_stop), "campaign_lock": bool(campaign_lock)})
    return {"real_owners": owners, "keyword_artifacts": artifacts,
            "exclusive_block": bool(owners),
            "blocked_by_control_plane_artifact_only": bool(artifacts) and not owners}


def gather_ownership_facts(lab_root=None):
    """Read the ownership facts the platform itself can observe, without allocating a session."""
    import os
    import subprocess
    from .runtime import process_inventory
    lab_root = Path(lab_root) if lab_root is not None else ROOT
    listed = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
                            capture_output=True, text=True, timeout=10, check=True)
    compute_pids = []
    for line in listed.stdout.splitlines():
        value = line.strip().split(",")[0].strip()
        if value.isdigit():
            compute_pids.append(int(value))
    lock_path = Path(lab_root) / ".runtime/worker.lock"
    lock = read_json(lock_path) if lock_path.exists() else None
    project = Path(lab_root).parents[1]
    return ownership_facts(
        compute_pids=compute_pids, lock=lock, process_rows=process_inventory(),
        project_stop=(project / "STOP").exists(),
        campaign_lock=(project / ".runtime" / "campaign.lock").exists())


def resource_window(*, render=True, scope="shared_project", facts=None):
    """Ask the existing platform whether the resource window is free, without spawning a worker.

    Measured cost is about 0.2 s of command-line and nvidia-smi inspection. Spawning the train CLI
    to discover the same refusal costs about 9 s of dataset verification plus a CUDA availability
    probe on every retry, so waiting on this probe is what keeps a blocked candidate from burning
    the budget on reloads. ``facts`` is injected by CPU tests so nothing here touches the platform.
    """
    import time
    from .runtime import Blocked as _Blocked
    from .runtime import preflight
    started = time.perf_counter()
    classification = None
    try:
        preflight(render=render, scope=scope)
        status, reason = "clear", None
    except _Blocked as exc:
        status, reason = "blocked", str(exc)
    except Exception as exc:                                # platform could not answer the question
        return {"status": "unknown", "reason": f"{type(exc).__name__}: {exc}",
                "probe_error": type(exc).__name__,
                "probe_ms": round((time.perf_counter() - started) * 1000, 1)}
    if status == "blocked":
        try:
            classification = gather_ownership_facts() if facts is None else facts()
        except Exception as exc:
            classification = {"status": "unknown", "reason": f"{type(exc).__name__}: {exc}"}
    return {"status": status, "reason": reason,
            "probe_ms": round((time.perf_counter() - started) * 1000, 1),
            "ownership": classification}


def bounded_resource_wait(*, probe, spawn, budget_seconds, poll_seconds=60, sleeper=None, clock=None,
                          on_event=None, stop_requested=None):
    """Wait for a resource window with a hard bound, then act exactly once.

    ``probe`` and ``spawn`` are injected so CPU tests never sleep or start a process. A block
    reserves no attempt and reloads nothing; the budget is spent on waiting, and exhausting it
    returns ``exhausted`` instead of silently advancing to the next scientific candidate. An
    operator stop is honoured immediately rather than after the remaining budget.
    """
    import time
    if sleeper is None:
        sleeper = time.sleep
    if clock is None:
        clock = time.monotonic
    started = clock()
    probes = spawns = 0
    probe_ms = 0.0
    while True:
        probes += 1
        window = probe()
        probe_ms += float(window.get("probe_ms") or 0.0)
        if window["status"] == "clear":
            break
        if window.get("probe_error"):
            return {"outcome": "probe_failed", "reason": window["reason"], "probes": probes,
                    "spawns": 0, "probe_ms": round(probe_ms, 1),
                    "wait_seconds": round(clock() - started, 3), "attempt_consumed": False}
        ownership = window.get("ownership") or {}
        if ownership.get("blocked_by_control_plane_artifact_only"):
            return {"outcome": "artifact_block", "reason": window.get("reason"),
                    "probes": probes, "spawns": 0, "probe_ms": round(probe_ms, 1),
                    "ownership": ownership,
                    "wait_seconds": round(clock() - started, 3), "attempt_consumed": False}
        if stop_requested and stop_requested():
            return {"outcome": "stopped", "reason": "operator_stop_requested", "probes": probes,
                    "spawns": 0, "probe_ms": round(probe_ms, 1),
                    "wait_seconds": round(clock() - started, 3), "attempt_consumed": False}
        if clock() - started + poll_seconds > budget_seconds:
            return {"outcome": "exhausted", "reason": window.get("reason"), "probes": probes,
                    "spawns": 0, "probe_ms": round(probe_ms, 1),
                    "wait_seconds": round(clock() - started, 3), "attempt_consumed": False}
        if on_event:
            on_event({"event": "resource_wait", "probe": probes, "reason": window.get("reason")})
        sleeper(poll_seconds)
    spawns += 1
    result = spawn()
    elapsed = {"probes": probes, "spawns": spawns, "probe_ms": round(probe_ms, 1),
               "wait_seconds": round(clock() - started, 3)}
    blocked = [marker for marker in RESOURCE_BLOCK_MARKERS if marker in str(getattr(result, "stderr", "") or "")]
    if blocked and getattr(result, "returncode", 1) not in (0, 3):
        return {"outcome": "blocked_after_clear_probe", "reason": blocked[0], **elapsed,
                "attempt_consumed": False, "result": result}
    return {"outcome": "spawned", "reason": None, **elapsed, "attempt_consumed": True, "result": result}


def elapsed_categories(*, wait_seconds=0.0, probe_ms=0.0, reload_avoided_seconds=0.0,
                       spawn_seconds=None, active_seconds=None, wall_seconds=None):
    """Keep infrastructure waiting, measured compute and unknown durations apart.

    The budget contract's active clock starts after input verification, resource preflight and the
    run manifest freeze, so waiting and reload overhead is simply absent from reported training
    seconds. Returning it as ``None`` is honest; calling it GPU compute is not.
    """
    unknown = [name for name, value in (("spawn_seconds", spawn_seconds),
                                        ("active_seconds", active_seconds),
                                        ("wall_seconds", wall_seconds)) if value is None]
    return {"waiting_wall_seconds": round(float(wait_seconds), 3),
            "resource_probe_ms": round(float(probe_ms), 1),
            "worker_reload_avoided_seconds": round(float(reload_avoided_seconds), 3),
            "measured_spawn_seconds": spawn_seconds,
            "measured_active_compute_seconds": active_seconds,
            "measured_wall_seconds": wall_seconds,
            "unknown_durations": sorted(unknown),
            "not_gpu_compute": ["waiting_wall_seconds", "resource_probe_ms",
                                "worker_reload_avoided_seconds"],
            "cuda_kernel_time_separately_measured": False}


def pool_disposition(pool_name, records, *, registered_seeds):
    """Report the adopted r2 disposition vocabulary: one arithmetic, three separate completeness flags.

    Rule v3, the dx gate and the home gate arithmetic are imported unchanged from
    :mod:`adjudication`. The field split follows the ADOPTED decisions in
    ``plans/20260928_v02_staged/NEXT_AFTER_03_05.md`` section 4: a missing or pending diagnostic
    never invalidates the home disposition, because the preregistration marks dx and lifted as
    non-gate promised outputs; it withholds only the complete-report declaration.
    """
    registered = [int(seed) for seed in registered_seeds]
    by_seed = {int(record["seed"]): record for record in records}
    delivered = [by_seed[seed] for seed in registered
                 if by_seed.get(seed, {}).get("disposition") == DISPOSITION_DELIVERED]
    with_home = sum(1 for record in delivered if record.get("home_successes", 0) >= 1)
    denominator = len(delivered)
    threshold = max(1, math.ceil(2 * denominator / 3))
    arithmetic = {"denominator": denominator,
                  "registered_candidates": len(registered),
                  "seeds_with_home_success": with_home,
                  "threshold": threshold,
                  "met": bool(delivered) and with_home >= threshold,
                  "share_of_delivered": (with_home / denominator) if denominator else None,
                  "share_basis": "delivered seeds only; None when nothing was delivered, never 0 per cent"}
    accounting_problems = []
    missing = sorted(set(registered) - set(by_seed))
    if missing:
        accounting_problems.append("candidates_unrecorded:" + ",".join(str(seed) for seed in missing))
    stalled = sorted(seed for seed, record in by_seed.items()
                     if record.get("disposition") not in SCIENTIFIC_DISPOSITIONS)
    if stalled:
        accounting_problems.append("candidates_without_scientific_disposition:" +
                                   ",".join(str(seed) for seed in stalled))
    for record in delivered:
        if record.get("home_outcome", {}).get("complete") is not True:
            accounting_problems.append(f"home_incomplete:{record['seed']}")
    diagnostics_complete = all(record.get("diag_status") == "complete" for record in delivered)
    diagnostic_problems = ["diagnostics_unverified:" + str(record["seed"]) for record in delivered
                           if record.get("diag_status") != "complete"]
    accounting_complete = not accounting_problems
    overall_valid = accounting_complete and diagnostics_complete
    branch = ("undetermined_technical_attrition" if not accounting_complete else
              ("no_delivery_after_complete_scientific_screening" if not delivered else
               ("gate_met" if arithmetic["met"] else "gate_not_met")))
    return {"pool": pool_name, "registered_seeds": registered,
            "home_gate_arithmetic": arithmetic,
            "candidate_accounting_complete": accounting_complete,
            "diagnostics_complete": diagnostics_complete,
            "overall_report_valid": overall_valid,
            "invalid_reasons": accounting_problems + diagnostic_problems,
            "accounting_problems": accounting_problems,
            "diagnostic_problems": diagnostic_problems,
            "scientific_branch": branch,
            "primary_gate_met": arithmetic["met"], "verdict_valid": overall_valid,
            "delivered": denominator, "delivered_seeds": [record["seed"] for record in delivered],
            "denominator": denominator, "primary_gate_threshold": threshold,
            "seeds_with_home_success": with_home,
            "delivered_only_home_share": arithmetic["share_of_delivered"],
            "home_success_uncertainty": wilson_interval(with_home, denominator),
            "candidate_yield": (denominator / len(registered)) if registered else None,
            "tiny_denominator_disclosure": (
                f"home arithmetic rests on {denominator} of {len(registered)} registered candidates; "
                "this is a yield figure with wide uncertainty, not population confirmation"
                if 0 < denominator <= 2 else None),
            "untrained_candidates": sorted(seed for seed in registered
                                           if by_seed.get(seed, {}).get("disposition")
                                           in (DISPOSITION_NOT_STARTED, DISPOSITION_RESOURCE_BLOCKED)),
            "attrition_seeds": stalled,
            "confirmation_claimed": False,
            "registered_screen_scope_note": "both seed groups passing is the registered limited "
                                            "seed-group screen; it does not independently prove a "
                                            "probability of 2/3 or a general success-profile mechanism",
            "dx_descriptive": {"by_seed": {record["seed"]: record.get("dx_gate") for record in delivered},
                               "passes": sum(1 for record in delivered if record.get("dx_gate") is True),
                               "fails": sum(1 for record in delivered if record.get("dx_gate") is False),
                               "gate_is_non_gate": True},
            "lifted_descriptive": {"by_seed": {record["seed"]: record.get("lifted") for record in delivered},
                                   "all_four_lifted": sum(1 for record in delivered
                                                          if (record.get("lifted") or 0) >= 4),
                                   "gate_is_non_gate": True},
            "diagnostic_status_by_seed": {record["seed"]: record.get("diag_status")
                                          for record in delivered},
            "cost": cost_summary(records)}


def training_report_final(path, *, final_step=FINAL_STEP):
    """True only when the report describes a finished training of the FINAL step count.

    A screening pause leaves a PAUSED report in the same run directory, so "the report exists and says
    COMPLETE" is not enough after a resume: the stale screening report can neither satisfy this nor be
    confused with a fresh one, because it records the screening step count. Observed live on 2026-09-28
    23:27, where candidate 881031 was accepted at 1000 updates and then logged as resume_error because
    the r1 driver read that stale report as the resume's outcome.
    """
    try:
        report = read_json(path)
    except (OSError, ValueError):
        return False, {"status": None, "steps": None, "complete": None}
    if not isinstance(report, dict):
        return False, {"status": None, "steps": None, "complete": None}
    summary = {"status": report.get("status"), "steps": report.get("steps"),
               "complete": report.get("complete")}
    satisfied = (report.get("status") == "COMPLETE" and report.get("complete") is True
                 and report.get("steps") == final_step)
    return satisfied, summary


def wilson_interval(successes, denominator, *, z=1.96):
    """Wilson score interval for a delivered-seed proportion, with no hidden precision claim."""
    if not denominator:
        return {"successes": 0, "denominator": 0, "centre": None, "interval_95": None,
                "note": "no delivered seeds; no proportion is computed"}
    successes = int(successes)
    proportion = successes / denominator
    z2 = z * z
    scale = 1.0 + z2 / denominator
    centre = (proportion + z2 / (2 * denominator)) / scale
    margin = (z / scale) * math.sqrt(proportion * (1 - proportion) / denominator
                                     + z2 / (4 * denominator * denominator))
    return {"successes": successes, "denominator": denominator, "centre": round(centre, 4),
            "interval_95": [round(max(0.0, centre - margin), 4), round(min(1.0, centre + margin), 4)],
            "method": "Wilson score interval, two-sided 95 per cent, descriptive only"}


def cost_summary(records):
    """Cost accounting for the arm, including attempts a resource block never reserved."""
    return {"candidates": len(records),
            "attempts_reserved": sum(1 for record in records if record.get("attempt_consumed")),
            "resource_blocks": sum(1 for record in records
                                   if record.get("disposition") == DISPOSITION_RESOURCE_BLOCKED),
            "active_seconds": round(sum(float(record.get("active_seconds") or 0.0)
                                        for record in records), 3)}


def ledger_from_log(entries):
    """Fold a DECISION_LOG into one record per candidate using the shared attempt merger."""
    merged = adj.merge_attempts(entries)
    by_seed = {}
    for entry in merged:
        seed = entry.get("seed")
        if seed is None:
            continue
        record = by_seed.setdefault(int(seed), {"seed": int(seed), "occurrences": 0})
        record["occurrences"] += int(entry.get("occurrences", 1))
        event = entry.get("event")
        if event == "delivered":
            record["disposition"] = DISPOSITION_DELIVERED
            home = entry.get("home") or {}
            record["home_successes"] = int(home.get("successes", 0))
            record["lifted"] = int(home.get("lifted", 0))
            record["diag_status"] = (entry.get("dx") or {}).get("status")
            if home.get("complete"):
                record["home_outcome"] = {"complete": True}
        elif event in ("discarded", "second_window_discard"):
            record["disposition"] = DISPOSITION_DISCARD
        elif event in ("screen_error", "screen_technical_exit", "resume_error",
                       "second_window_error", "evaluate_error"):
            record.setdefault("disposition", DISPOSITION_TECHNICAL_EXIT)
        elif event == "resource_block":
            record.setdefault("disposition", DISPOSITION_RESOURCE_BLOCKED)
        elif event == "window_unknown":
            record.setdefault("disposition", DISPOSITION_WINDOW_UNKNOWN)
        elif event == "operator_pause_honored":
            record.setdefault("disposition", DISPOSITION_OPERATOR_PAUSED)
    for record in by_seed.values():
        record.setdefault("disposition", DISPOSITION_NOT_STARTED)
    return [by_seed[seed] for seed in sorted(by_seed)]
