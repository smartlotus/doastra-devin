"""A02: rebuild the RC1 result tables from raw run receipts on disk.

Read-only over every historical run. Independent minimal parser: it recomputes the
manifest identity digest, re-hashes each episode trace, and classifies each planned job
into one mutually exclusive category. It never rewrites a run file and never converts a
missing or technical outcome into a policy failure.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
LAB = PROJECT / "extensions" / "manipulation_lab"
EVAL_ROOT = LAB / "runs" / "evaluation"
TRAIN_ROOT = LAB / "runs" / "training"
OUT = PROJECT / "reports" / "research_audit_20261001" / "rev_001"

# Transcribed aggregate table from the package's already-read CONDITION_RATES.csv.
# Used only as a reconciliation target, never as a source of truth.
TRANSCRIBED = {
    "planned": 1500,
    "observed": 1493,
    "by_arm": {"BC": {"successes": 34, "observed": 493},
               "UNIFORM_CONSISTENCY": {"successes": 0, "observed": 500},
               "VALIDITY_WEIGHTED": {"successes": 0, "observed": 500}},
}

ARMS = ("bc", "uniform_consistency", "validity_weighted")
ARM_LABEL = {"bc": "BC", "uniform_consistency": "UNIFORM_CONSISTENCY",
             "validity_weighted": "VALIDITY_WEIGHTED"}
MAX_HASH_BYTES = 64 * 1024 * 1024


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha256_file(path: Path, *, cap: int | None = MAX_HASH_BYTES):
    size = path.stat().st_size
    if cap is not None and size > cap:
        return None, size, "SKIPPED_TOO_LARGE"
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest(), size, "OK"


def read_json_lenient(path: Path):
    """Return (value, error). A broken JSON file is a finding, never a silent skip."""
    try:
        return json.loads(path.read_text(encoding="utf-8-sig")), None
    except Exception as exc:  # noqa: BLE001
        return None, f"{type(exc).__name__}: {exc}"


def parse_model(run_name: str):
    # rc1_pilot_<arm>_seed<seed>_<qa|qb>_spatial_20260930_0NN
    core = run_name
    arm = None
    for a in ARMS:
        token = f"rc1_pilot_{a}_seed"
        if core.startswith(token):
            arm = a
            core = core[len(token):]
            break
    if arm is None:
        return None
    seed_part, rest = core.split("_", 1)
    queue = rest.split("_")[0]
    spatial = "_spatial_" in run_name
    return {"arm": arm, "seed": int(seed_part.replace("seed", "")), "queue": queue,
            "spatial": spatial}


def audit_episode(run_dir: Path, job: dict, *, hash_traces: bool, manifest_identity=None):
    index = int(job["index"])
    dest = run_dir / "episodes" / f"{index:03d}"
    partial = run_dir / f"budget_partial_{index:03d}.npz"
    row = {
        "run": run_dir.name,
        "job_index": index,
        "seed": int(job["seed"]),
        "condition_id": job["condition"]["id"],
        "condition_kind": job["condition"]["kind"],
        "condition_delta": job["condition"]["delta"],
        "episode_dir": (dest / "episode.json").relative_to(PROJECT).as_posix()
        if dest.is_dir() else None,
    }
    if not dest.is_dir():
        if partial.is_file():
            ph, psize, pstate = sha256_file(partial) if hash_traces else (None, partial.stat().st_size, "NOT_HASHED")
            row.update(category="INCOMPLETE_BUDGET_OR_PAUSE", outcome="NOT_MEASURED",
                       detail=f"budget_partial artifact present ({psize} bytes, {pstate})",
                       trace_sha256_recorded=None, trace_sha256_actual=ph,
                       bytes=psize, hash_status=pstate)
        else:
            row.update(category="NOT_STARTED", outcome="NOT_MEASURED",
                       detail="no episode directory and no budget_partial artifact",
                       trace_sha256_recorded=None, trace_sha256_actual=None,
                       bytes=None, hash_status="NOT_APPLICABLE")
        row["excluded_from_policy_denominator"] = True
        return row

    rec, err = read_json_lenient(dest / "episode.json")
    if err:
        row.update(category="CORRUPT", outcome="NOT_MEASURED",
                   detail=f"episode.json unreadable: {err}",
                   trace_sha256_recorded=None, trace_sha256_actual=None,
                   bytes=None, hash_status="ERROR")
        row["excluded_from_policy_denominator"] = True
        return row

    trace = dest / "trace.npz"
    recorded = rec.get("trace_sha256")
    actual = size = status = None
    if hash_traces:
        if trace.is_file():
            actual, size, status = sha256_file(trace)
        else:
            status = "MISSING_TRACE_FILE"
    else:
        status = "NOT_RUN"
    row.update(
        success=bool(rec.get("success")),
        lifted=bool(rec.get("lifted")),
        termination=rec.get("termination"),
        error=rec.get("error"),
        steps=rec.get("steps"),
        clipped_actions=rec.get("clipped_actions"),
        trace_sha256_recorded=recorded,
        trace_sha256_actual=actual,
        bytes=size,
        hash_status=status,
        identity_matches_manifest=(rec.get("identity") == manifest_identity),
    )
    if status in ("MISSING_TRACE_FILE", "ERROR") or (
        hash_traces and recorded and actual and recorded != actual
    ):
        row.update(category="CORRUPT", outcome="NOT_MEASURED", excluded_from_policy_denominator=True,
                   detail=f"trace integrity failure: status={status} recorded={recorded} actual={actual}")
        return row
    if not hash_traces:
        row.update(category="COMPLETED_UNHASHED", outcome=None,
                   excluded_from_policy_denominator=None,
                   detail="episode.json parsed; trace hashing disabled by flag")
        return row
    term = rec.get("termination")
    if term not in ("success", "policy_failure", "timeout"):
        row.update(category="COMPLETED_ELIGIBLE", outcome="UNKNOWN_TERMINATION",
                   excluded_from_policy_denominator=True,
                   detail=f"unrecognised termination label {term!r}")
        return row
    if term == "success" and rec.get("error"):
        row.update(category="TECHNICAL_FAILURE_WITHOUT_VALID_OUTCOME", outcome="TECHNICAL",
                   excluded_from_policy_denominator=True,
                   detail=f"success flagged with error {rec['error']!r}")
        return row
    category = "COMPLETED_ELIGIBLE"
    outcome = "SUCCESS" if rec.get("success") else (
        "POLICY_FAILURE" if term == "policy_failure" else "TASK_TIMEOUT")
    if rec.get("error"):
        # A step-raised ValueError recorded as policy_failure is the historical lab
        # convention; flag it for the reconciliation report instead of silently accepting.
        row["labeling_note"] = (
            f"termination={term} with error={rec['error']!r}: the lab counts a raised step "
            "error as policy_failure, which is a policy-vs-technical labelling question, "
            "not a reclassification by this audit")
    row.update(category=category, outcome=outcome, excluded_from_policy_denominator=False,
               detail=None)
    return row


def audit_run(run_dir: Path, parsed: dict, *, hash_traces: bool):
    manifest, err = read_json_lenient(run_dir / "manifest.json")
    meta = {"run": run_dir.name, "path": run_dir.relative_to(PROJECT).as_posix(),
            "arm": parsed["arm"], "arm_label": ARM_LABEL[parsed["arm"]],
            "seed": parsed["seed"], "queue": parsed["queue"], "spatial": parsed["spatial"],
            "manifest_error": err}
    if err or manifest is None:
        meta["status"] = "MANIFEST_UNREADABLE"
        return meta, []
    identity = manifest.get("identity", {})
    digest_ok = hashlib.sha256(canonical(identity).encode()).hexdigest() == manifest.get("identity_hash")
    progress, perr = read_json_lenient(run_dir / "progress.json") if (run_dir / "progress.json").exists() else ({}, None)
    jobs = manifest.get("jobs", [])
    cond_ids = [c["id"] for c in identity.get("conditions", [])]
    radius = {(0.0, 0.0): None}
    deltas = [c.get("delta") for c in identity.get("conditions", []) if c.get("kind") == "joint"]
    meta.update(
        status="OK",
        task=identity.get("spec", {}).get("task") if isinstance(identity.get("spec"), dict) else None,
        identity_digest_ok=digest_ok,
        identity_hash_recorded=manifest.get("identity_hash"),
        conditions=cond_ids,
        condition_deltas=deltas,
        max_magnitude_delta=max((max(abs(d[0]), abs(d[1])) for d in deltas), default=None),
        planned_jobs=len(jobs),
        max_seconds=identity.get("max_seconds"),
        purpose=identity.get("purpose"),
        checkpoint_path=identity.get("checkpoint_path"),
        checkpoint_sha256=identity.get("checkpoint_sha256"),
        training_identity_digest=identity.get("training_identity", {}).get("identity_hash")
        if isinstance(identity.get("training_identity"), dict) else None,
        source_archive_sha256=manifest.get("source_archive_sha256"),
        action_transform=identity.get("action_transform"),
        gpu=identity.get("gpu"),
        progress_status=(progress or {}).get("status"),
        progress_done=(progress or {}).get("done"),
        progress_total=(progress or {}).get("total"),
        progress_elapsed=(progress or {}).get("elapsed_seconds", (progress or {}).get("elapsed")),
        progress_budget_seconds=(progress or {}).get("budget_seconds"),
        progress_pid=(progress or {}).get("pid"),
        progress_successes=(progress or {}).get("successes"),
        progress_failures=(progress or {}).get("failures"),
        progress_error=perr,
        episode_dirs_unexpected=sorted(
            p.name for p in (run_dir / "episodes").iterdir()
            if (run_dir / "episodes").is_dir()
            and p.name not in {f"{int(j['index']):03d}" for j in jobs}
        ) if (run_dir / "episodes").is_dir() else [],
        budget_partial_artifacts=sorted(p.name for p in run_dir.glob("budget_partial_*.npz")),
        has_evaluation_report=(run_dir / "EVALUATION_REPORT.json").is_file(),
        has_source_zip=(run_dir / "source.zip").is_file(),
    )
    rows = []
    for job in jobs:
        r = audit_episode(run_dir, job, hash_traces=hash_traces,
                          manifest_identity=manifest.get("identity_hash"))
        rows.append(r)
    return meta, rows


def condition_counts(rows):
    """Per (arm, seed, queue, condition): planned/observed/eligible/successes."""
    table = {}
    for r in rows:
        key = (r["run"], r["condition_id"])
        cell = table.setdefault(key, {"run": r["run"], "condition": r["condition_id"],
                                      "planned": 0, "observed": 0, "eligible": 0,
                                      "successes": 0, "policy_failures": 0, "timeouts": 0,
                                      "technical": 0, "incomplete": 0, "not_started": 0,
                                      "corrupt": 0})
        cell["planned"] += 1
        cat = r.get("category")
        if cat == "COMPLETED_ELIGIBLE":
            cell["observed"] += 1
            cell["eligible"] += 1
            cell["successes"] += int(bool(r.get("success")))
            if r.get("outcome") == "POLICY_FAILURE":
                cell["policy_failures"] += 1
            elif r.get("outcome") == "TASK_TIMEOUT":
                cell["timeouts"] += 1
        elif cat == "INCOMPLETE_BUDGET_OR_PAUSE":
            cell["incomplete"] += 1
        elif cat == "NOT_STARTED":
            cell["not_started"] += 1
        elif cat == "CORRUPT":
            cell["corrupt"] += 1
        elif cat == "TECHNICAL_FAILURE_WITHOUT_VALID_OUTCOME":
            cell["technical"] += 1
        elif cat == "COMPLETED_UNHASHED":
            cell["observed"] += 1
    return table


def arm_matrix(cell_table, runs_meta):
    """Equal-weight condition means per model, then per arm; only spatial main matrix."""
    per_model = {}
    for meta in runs_meta:
        if not meta.get("spatial"):
            continue
        conds = {}
        for (run, cond), cell in cell_table.items():
            if run != meta["run"]:
                continue
            conds[cond] = cell
        home = conds.get("home", {})
        shifted = [c for k, c in conds.items() if k != "home"]
        eligible = sum(c["eligible"] for c in conds.values())
        succ = sum(c["successes"] for c in conds.values())
        per_model[meta["run"]] = {
            "arm": meta["arm_label"], "seed": meta["seed"], "queue": meta["queue"],
            "planned": meta["planned_jobs"], "eligible": eligible, "successes": succ,
            "home_eligible": home.get("eligible", 0), "home_successes": home.get("successes", 0),
            "shifted_eligible": sum(c["eligible"] for c in shifted),
            "shifted_successes": sum(c["successes"] for c in shifted),
            "G_shifted_mean_rate": (sum((c["successes"] / c["eligible"]) for c in shifted if c["eligible"]) / len(shifted)) if shifted and all(c["eligible"] for c in shifted) else None,
            "H_home_rate": (home["successes"] / home["eligible"]) if home.get("eligible") else None,
            "conditions": {k: {"eligible": c["eligible"], "successes": c["successes"],
                               "planned": c["planned"], "incomplete": c["incomplete"],
                               "not_started": c["not_started"]} for k, c in conds.items()},
        }
    return per_model


def contrasts(per_model):
    """dG/dH vs the BC control at queue/seed level, equal weights per 04 section 4."""
    out = {}
    for arm in ("UNIFORM_CONSISTENCY", "VALIDITY_WEIGHTED"):
        per_queue = {}
        for queue in ("qa", "qb"):
            pairs = []
            for key, model in per_model.items():
                if model["arm"] != arm or model["queue"] != queue:
                    continue
                ctrl = next((m for k, m in per_model.items()
                             if m["arm"] == "BC" and m["queue"] == queue and m["seed"] == model["seed"]),
                            None)
                if ctrl is None:
                    pairs.append({"seed": model["seed"], "status": "NO_MATCHING_BC_CONTROL",
                                  "dG_pp": None, "dH_pp": None})
                    continue
                if model["G_shifted_mean_rate"] is None or ctrl["G_shifted_mean_rate"] is None:
                    pairs.append({"seed": model["seed"], "status": "INCOMPLETE_CONDITION_DENOMINATOR",
                                  "dG_pp": None, "dH_pp": None,
                                  "note": "mean rate requires every shifted condition to have a non-zero eligible denominator"})
                    continue
                pairs.append({
                    "seed": model["seed"], "status": "COMPUTED",
                    "treatment_eligible": model["eligible"], "control_eligible": ctrl["eligible"],
                    "dG_pp": 100 * (model["G_shifted_mean_rate"] - ctrl["G_shifted_mean_rate"]),
                    "dH_pp": 100 * ((model["H_home_rate"] or 0) - (ctrl["H_home_rate"] or 0)),
                })
            done = [p for p in pairs if p["status"] == "COMPUTED"]
            per_queue[queue] = {
                "pairs": pairs,
                "mean_dG_pp": (sum(p["dG_pp"] for p in done) / len(done)) if done else None,
                "n_computed": len(done),
            }
        q_means = [v["mean_dG_pp"] for v in per_queue.values() if v["mean_dG_pp"] is not None]
        out[arm] = {"per_queue": per_queue,
                    "primary_mean_dG_pp": (sum(q_means) / len(q_means)) if q_means else None,
                    "note": "primary = equal weight over data queues then over optimizer seeds; "
                            "a queue with no computed pair does not silently contribute zero"}
    return out


def sensitivity_missing(per_model):
    """Boundary analysis for the missing episodes: never fills them in."""
    missing = {}
    for key, m in per_model.items():
        gap = m["planned"] - m["eligible"]
        if gap > 0:
            missing[key] = {"planned": m["planned"], "eligible": m["eligible"], "missing": gap,
                            "arm": m["arm"], "seed": m["seed"], "queue": m["queue"]}
    return missing


def budget_reconciliation(runs_meta):
    rows = []
    for meta in runs_meta:
        budget = meta.get("max_seconds")
        elapsed = meta.get("progress_elapsed")
        recorded_budget = meta.get("progress_budget_seconds")
        if budget is None:
            budget = recorded_budget
        rows.append({
            "run": meta["run"], "spatial": meta.get("spatial"),
            "max_seconds": budget, "manifest_budget_seconds": meta.get("max_seconds"),
            "progress_budget_seconds": recorded_budget,
            "progress_elapsed_seconds": elapsed,
            "overrun_budget_seconds": (elapsed - recorded_budget)
            if (isinstance(elapsed, (int, float)) and recorded_budget) else None,
            "delta_seconds": (elapsed - budget) if (isinstance(elapsed, (int, float)) and budget) else None,
            "progress_status": meta.get("progress_status"),
            "progress_done": meta.get("progress_done"),
            "progress_total": meta.get("progress_total"),
            "planned_jobs": meta.get("planned_jobs"),
            "budget_compliant_needs_ledger": True,
            "note": "elapsed is the durable meter value recorded at the moment progress was last "
                    "written; comparing it to max_seconds is a record-level check, not a measured "
                    "accounting of load/verify/active time",
        })
    return rows


def training_closure(runs_meta):
    """Check each referenced training run reached step_005000 and is COMPLETE."""
    out = []
    for meta in runs_meta:
        cp = meta.get("checkpoint_path")
        entry = {"run": meta["run"], "checkpoint_path": cp}
        if not cp:
            entry["status"] = "NO_CHECKPOINT_PATH_IN_MANIFEST"
            out.append(entry)
            continue
        p = Path(cp)
        if not p.is_absolute():
            p = LAB / cp
        if not p.exists():
            entry.update(status="CHECKPOINT_PATH_ABSENT", exists=False)
            out.append(entry)
            continue
        train_run = p.parent.parent
        prog, err = read_json_lenient(train_run / "progress.json") if (train_run / "progress.json").exists() else ({}, None)
        state, serr = read_json_lenient(p / "checkpoint.json") if (p / "checkpoint.json").exists() else ({}, None)
        entry.update(
            exists=True,
            train_run=train_run.relative_to(PROJECT).as_posix(),
            train_status=(prog or {}).get("status"),
            train_step=(state or {}).get("step"),
            train_updates=(state or {}).get("updates") or (prog or {}).get("step"),
            final_checkpoint_present=(p / "state.pt").is_file(),
            errors=[e for e in (err, serr) if e],
        )
        out.append(entry)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-trace-hash", action="store_true",
                    help="parse receipts only; skip per-episode trace re-hashing")
    ap.add_argument("--limit-runs", type=int, default=None)
    args = ap.parse_args(argv)

    hash_traces = not args.no_trace_hash
    OUT.mkdir(parents=True, exist_ok=True)
    if not EVAL_ROOT.is_dir():
        print(json.dumps({"error": f"missing {EVAL_ROOT}"}))
        return 2
    found = []
    for run_dir in sorted(p for p in EVAL_ROOT.iterdir() if p.is_dir()):
        parsed = parse_model(run_dir.name)
        if parsed is None:
            continue
        if not (run_dir / "manifest.json").is_file():
            found.append((run_dir, parsed, {"run": run_dir.name, "status": "NO_MANIFEST",
                                           "spatial": parsed["spatial"]}, []))
            continue
        meta, rows = audit_run(run_dir, parsed, hash_traces=hash_traces)
        found.append((run_dir, parsed, meta, rows))
    if args.limit_runs:
        found = found[: args.limit_runs]

    metas = [f[2] for f in found]
    rows = [r for f in found for r in f[3]]
    for meta, row in [(f[2], r) for f in found for r in f[3]]:
        row.setdefault("arm", meta.get("arm_label"))
        row.setdefault("seed", meta.get("seed"))
        row.setdefault("queue", meta.get("queue"))
        row.setdefault("spatial", meta.get("spatial"))

    with open(OUT / "JOB_AUDIT.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n")

    cell_table = condition_counts(rows)
    main_model = arm_matrix(cell_table, metas)
    spatial_rows = [r for r in rows if r.get("spatial")]
    totals = {
        "planned": sum(m.get("planned_jobs", 0) or 0 for m in metas if m.get("spatial")),
        "observed": sum(1 for r in spatial_rows if r.get("category") in ("COMPLETED_ELIGIBLE", "COMPLETED_UNHASHED")),
        "eligible": sum(1 for r in spatial_rows if r.get("category") == "COMPLETED_ELIGIBLE"),
        "successes": sum(1 for r in spatial_rows if r.get("category") == "COMPLETED_ELIGIBLE" and r.get("success")),
        "incomplete_budget_or_pause": sum(1 for r in spatial_rows if r.get("category") == "INCOMPLETE_BUDGET_OR_PAUSE"),
        "not_started": sum(1 for r in spatial_rows if r.get("category") == "NOT_STARTED"),
        "corrupt": sum(1 for r in spatial_rows if r.get("category") == "CORRUPT"),
        "technical": sum(1 for r in spatial_rows if r.get("category") == "TECHNICAL_FAILURE_WITHOUT_VALID_OUTCOME"),
    }
    by_arm = {}
    for arm_label in ("BC", "UNIFORM_CONSISTENCY", "VALIDITY_WEIGHTED"):
        sel = [r for r in spatial_rows if r.get("arm") == arm_label]
        elig = [r for r in sel if r.get("category") == "COMPLETED_ELIGIBLE"]
        home = [r for r in elig if r["condition_id"] == "home"]
        shifted = [r for r in elig if r["condition_id"] != "home"]
        by_arm[arm_label] = {
            "planned": len(sel),
            "observed": len(sel) - sum(1 for r in sel if r.get("category") in ("NOT_STARTED",)),
            "eligible": len(elig),
            "successes": sum(1 for r in elig if r.get("success")),
            "home": {"eligible": len(home), "successes": sum(1 for r in home if r.get("success"))},
            "shifted": {"eligible": len(shifted), "successes": sum(1 for r in shifted if r.get("success"))},
            "missing": sum(1 for r in sel if r.get("category") == "NOT_STARTED"),
            "incomplete": sum(1 for r in sel if r.get("category") == "INCOMPLETE_BUDGET_OR_PAUSE"),
            "policy_failures": sum(1 for r in elig if r.get("outcome") == "POLICY_FAILURE"),
            "timeouts": sum(1 for r in elig if r.get("outcome") == "TASK_TIMEOUT"),
            "technical_failures": sum(1 for r in sel if r.get("category") == "TECHNICAL_FAILURE_WITHOUT_VALID_OUTCOME"),
        }
    identity_ok = totals["planned"] == (
        totals["eligible"] + totals["incomplete_budget_or_pause"] + totals["not_started"]
        + totals["corrupt"] + totals["technical"])

    recon = {
        "transcribed_from_package": TRANSCRIBED,
        "recomputed_from_receipts": {
            "planned": totals["planned"], "eligible": totals["eligible"],
            "by_arm": {k: {"successes": v["successes"], "observed": v["eligible"]}
                       for k, v in by_arm.items()},
        },
        "count_identity_holds": identity_ok,
        "counts": totals,
        "by_arm": by_arm,
        "per_model": main_model,
        "contrasts_vs_bc": contrasts(main_model),
        "missing_by_model": sensitivity_missing(main_model),
        "conflicts": [],
    }
    for arm, exp in TRANSCRIBED["by_arm"].items():
        got = by_arm.get(arm, {})
        if got.get("successes") != exp["successes"] or got.get("eligible") != exp["observed"]:
            recon["conflicts"].append({
                "arm": arm, "transcribed": exp,
                "recomputed": {"successes": got.get("successes"), "observed": got.get("eligible")},
                "resolution": "recomputed receipts take precedence; report the conflict, do not force agreement"})
    if totals["planned"] != TRANSCRIBED["planned"] or totals["eligible"] != TRANSCRIBED["observed"]:
        recon["conflicts"].append({
            "field": "campaign planned/observed",
            "transcribed": {"planned": TRANSCRIBED["planned"], "observed": TRANSCRIBED["observed"]},
            "recomputed": {"planned": totals["planned"], "observed": totals["eligible"]},
            "resolution": "recomputed receipts take precedence"})

    _write(OUT / "CONDITION_COUNTS.json", {
        "schema": "condition-counts-v1",
        "scope": "RC1 pilot spatial main matrix (runs/evaluation/rc1_pilot_*_spatial_*)",
        "trace_hashing": "enabled" if hash_traces else "disabled by --no-trace-hash",
        "totals": totals,
        "count_identity_holds": identity_ok,
        "by_arm": by_arm,
        "cells": {f"{k[0]}|{k[1]}": v for k, v in sorted(cell_table.items())},
        "per_model": main_model,
        "contrasts_vs_bc": contrasts(main_model),
        "non_spatial_runs": [m["run"] for m in metas if not m.get("spatial")],
    })
    _write(OUT / "RC1_CORRECTION.json", recon)
    _write(OUT / "BUDGET_RECONCILIATION.json", {
        "schema": "budget-reconciliation-v1",
        "runs": budget_reconciliation(metas),
        "training_runs": training_closure(metas),
        "open_question_600_vs_845": (
            "The sampled run recorded max_seconds=600 and progress elapsed=845.735 s. This audit "
            "reports both fields as written and does not attribute a single cause: load/verify/save "
            "accounting, recovery sessions, and the durable meter's write timing are separate "
            "candidates that need the elapsed.json and per-session ledger to resolve."),
    })
    _write(OUT / "RUN_MANIFEST_SUMMARY.json", {"runs": metas})

    print(json.dumps({
        "runs": len(metas),
        "spatial_runs": sum(1 for m in metas if m.get("spatial")),
        "planned": totals["planned"], "eligible": totals["eligible"],
        "successes": totals["successes"],
        "incomplete": totals["incomplete_budget_or_pause"],
        "not_started": totals["not_started"], "corrupt": totals["corrupt"],
        "count_identity_holds": identity_ok,
        "conflicts": len(recon["conflicts"]),
        "by_arm": {k: (v["successes"], v["eligible"]) for k, v in by_arm.items()},
    }, ensure_ascii=False))
    return 0


def _write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
                   encoding="utf-8", newline="\n")
    os.replace(tmp, path)


if __name__ == "__main__":
    raise SystemExit(main())
