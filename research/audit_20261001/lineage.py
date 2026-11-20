"""A04: data family, exposure and normalisation accounting.

Families come from the generation causality (base reset seed), not from the per-episode seed: a
shifted attempt drawn with its own seed is still the same family as its home source. Splits must
be family-disjoint. Already-exposed historical data is reported as exposed; it is never
re-partitioned into a "new blind set".
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
LAB = PROJECT / "extensions" / "manipulation_lab"
TRAIN_ROOT = LAB / "runs" / "training"
OUT = PROJECT / "reports" / "research_audit_20261001" / "rev_001"

ROLES = ("train", "calibration", "validation", "test")


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def family_id(record: dict) -> str:
    """Family = generation causality: queue + base reset seed, never the attempt seed."""
    base = record.get("base_seed", record.get("reset_seed", record.get("seed")))
    return f"{record.get('generation_queue_id', 'unknown-queue')}|base={base}"


def build_records(episodes) -> dict:
    """Normalise raw episode rows into the lineage schema, keeping unknowns explicit."""
    out = {}
    for row in episodes:
        episode_id = row.get("id") or row.get("episode_id")
        if not episode_id:
            continue
        rec = {
            "episode_id": episode_id,
            "generation_queue_id": row.get("generation_queue_id", "UNRECORDED"),
            "attempt_id": row.get("attempt_id", "UNRECORDED"),
            "reset_seed": row.get("reset_seed", row.get("seed")),
            "base_seed": row.get("base_seed", row.get("seed")),
            "condition_id": row.get("condition_id", row.get("condition", "home")),
            "source_run": row.get("source_run", "UNRECORDED"),
            "source_trace_sha256": row.get("source_trace_sha256", row.get("trace_sha256")),
            "accepted": bool(row.get("accepted", True)),
            "split": row.get("split", row.get("partition", "UNRECORDED")),
            "exposure_roles": sorted(set(row.get("exposure_roles", []))),
            "task_contract_sha256": row.get("task_contract_sha256"),
        }
        rec["family_id"] = family_id(rec)
        out[episode_id] = rec
    return out


def validate_splits(records: dict) -> dict:
    """Every family must live in exactly one split; renaming an episode cannot evade it."""
    by_family = {}
    for rec in records.values():
        by_family.setdefault(rec["family_id"], set()).add(rec["split"])
    violations = sorted(
        [{"family_id": fam, "splits": sorted(splits)}
         for fam, splits in by_family.items() if len(splits) > 1])
    unrecorded = sorted({r["episode_id"] for r in records.values() if r["split"] == "UNRECORDED"})
    return {
        "families": len(by_family),
        "episodes": len(records),
        "family_split_violations": violations,
        "violation_count": len(violations),
        "episodes_without_recorded_split": unrecorded,
        "admissible": not violations and not unrecorded,
        "rule": "split assignment is enforced at family level; an episode rename keeps its family",
    }


def cross_byte_integrity(records: dict, dataset_digest: str) -> dict:
    """Any change to a recorded source byte must invalidate the dataset identity."""
    def identity(mapping):
        payload = canonical({k: v["source_trace_sha256"] for k, v in sorted(mapping.items())})
        return hashlib.sha256((payload + dataset_digest).encode()).hexdigest()

    before = identity(records)
    mutated = {}
    first = next(iter(sorted(records)))
    for key, value in records.items():
        mutated[key] = dict(value, source_trace_sha256=("0" * 64 if key == first
                                                        else value["source_trace_sha256"]))
    after = identity(mutated)
    renamed = {}
    for key, value in records.items():
        renamed[f"renamed_{key}"] = dict(value, episode_id=f"renamed_{key}")
    after_rename = identity(renamed)
    return {"identity_before": before, "identity_after_single_byte_edit": after,
            "change_detected": before != after,
            "identity_after_rename_only": after_rename,
            "rename_alone_changes_nothing": before == after_rename,
            "rule": "identity binds the recorded trace hash, so an episode rename cannot evade it while any byte edit is caught"}


def exposure_ledger(records: dict, usage: dict) -> dict:
    """Per-role consumed id sets. Calibration material can never be claimed as unviewed."""
    rows = {}
    for role in ROLES:
        ids = sorted(usage.get(role, []))
        rows[role] = {"consumed_ids": ids, "count": len(ids),
                      "claimable_as_blind": role in ("test",) and len(usage.get(role, [])) > 0
                      and not any(i in usage.get("calibration", []) for i in ids)}
    calib = set(usage.get("calibration", []))
    test = set(usage.get("test", []))
    return {
        "by_role": rows,
        "calibration_leaked_into_test": sorted(calib & test),
        "rule": "material used to choose tau, lambda or a threshold is exposed and may not be re-claimed as unseen test data",
        "admitted": not (calib & test),
    }


def stats_audit(records: dict, *, train_ids, arm_stats: dict, episode_windows: dict) -> dict:
    """Train-only fitting, one shared physical scale, and separately kept window counters."""
    train_only_ok = all(set(v.get("fitted_on_ids", set())) <= set(train_ids)
                        for v in arm_stats.values())
    scales = {name: v.get("physical_action_scale_m") for name, v in arm_stats.items()}
    shared_scale = len({canonical(s) for s in scales.values()}) == 1
    ess = {}
    weights = np.asarray(list(episode_windows.values()), dtype=np.float64) if episode_windows else np.zeros(1)
    if weights.sum() > 0:
        p = weights / weights.sum()
        ess["weighted_pair_ess"] = float(1.0 / (p ** 2).sum())
    else:
        ess["weighted_pair_ess"] = None
    return {
        "statistics_fitted_on_train_only": train_only_ok,
        "arms_share_one_physical_scale": shared_scale,
        "per_arm_scale_m": scales,
        "scale_source_and_floor": arm_stats.get("PAIRED_BC", {}).get("scale_provenance",
                                                                      "UNRECORDED - must be frozen before any arm runs"),
        "independent_counters": {
            "attempted_windows": int(sum(float(v) for v in episode_windows.values())
                                     if all(not isinstance(v, dict) for v in episode_windows.values())
                                     else sum(float(v.get("attempted", 0))
                                              for v in episode_windows.values())),
            "accepted_episodes": len([r for r in records.values() if r["accepted"]]),
            "selected_episodes": len(train_ids),
            "n_base_families": len({r["family_id"] for r in records.values()}),
            "n_episodes": len(records),
            "n_pairs": len(episode_windows),
            "emitted_windows": None},
        "weighted_ess": ess,
        "forbidden_statement": "ESS is not a count of independent demonstrations",
        "note": "attempted, accepted, selected and emitted windows are four different fields and are never substituted for one another",
    }


def synthetic_counterexamples() -> dict:
    """The acceptance-named rejections, exercised without touching any real dataset."""
    home_shift_family = build_records([
        {"id": "ep_home_001", "seed": 7001, "base_seed": 7000, "condition_id": "home", "split": "train",
         "generation_queue_id": "q1", "trace_sha256": "a" * 64},
        {"id": "ep_shift_001", "seed": 9142, "base_seed": 7000, "condition_id": "joint_x_p10mm",
         "split": "validation", "generation_queue_id": "q1", "trace_sha256": "b" * 64}])
    renamed = build_records([
        {"id": "ep_renamed_train", "seed": 7001, "base_seed": 7000, "split": "train",
         "generation_queue_id": "q1", "trace_sha256": "a" * 64},
        {"id": "totally_different_name", "seed": 55555, "base_seed": 7000, "split": "test",
         "generation_queue_id": "q1", "trace_sha256": "b" * 64}])
    clean = build_records([
        {"id": "ep_a", "seed": 1, "base_seed": 1, "split": "train", "generation_queue_id": "q1",
         "trace_sha256": "c" * 64},
        {"id": "ep_b", "seed": 2, "base_seed": 2, "split": "validation", "generation_queue_id": "q1",
         "trace_sha256": "d" * 64}])
    calib_test = exposure_ledger({}, {"train": ["ep_a"], "calibration": ["ep_x"], "test": ["ep_x"]})
    return {
        "home_and_shift_same_family_across_split": {
            "result": validate_splits(home_shift_family), "must_be_rejected": True},
        "rename_does_not_evade_family": {
            "result": validate_splits(renamed), "must_be_rejected": True},
        "family_disjoint_split_passes": {"result": validate_splits(clean), "must_be_accepted": True},
        "calibration_used_on_test_blocks": {"result": calib_test, "must_be_rejected": True},
        "byte_change_changes_identity": cross_byte_integrity(
            clean, "e" * 64),
    }


def discover_real_bundle():
    """Read the RC1 training manifests to locate the dataset bundle and its frozen arm fields."""
    found = []
    if not TRAIN_ROOT.is_dir():
        return found, "TRAINING_RUN_ROOT_ABSENT"
    for run in sorted(p for p in TRAIN_ROOT.iterdir() if p.is_dir() and p.name.startswith("rc1_pilot")):
        manifest = run / "manifest.json"
        if not manifest.is_file():
            found.append({"run": run.name, "status": "NO_MANIFEST"})
            continue
        try:
            value = json.loads(manifest.read_text(encoding="utf-8-sig"))
        except Exception as exc:  # noqa: BLE001
            found.append({"run": run.name, "status": f"MANIFEST_PARSE_ERROR {type(exc).__name__}: {exc}"})
            continue
        ident = value.get("identity", {})
        rc1 = ident.get("rc1") or {}
        training = ident.get("training") or {}
        sampling = ident.get("sampling") or {}
        found.append({
            "run": run.name,
            "path": run.relative_to(PROJECT).as_posix(),
            "dataset_field": ident.get("dataset"),
            "dataset_sha256": ident.get("dataset_sha256"),
            "arm": rc1.get("arm") or training.get("arm"),
            "tau": rc1.get("tau"),
            "lam": rc1.get("lam"),
            "loss_text": rc1.get("loss"),
            "pair_count": rc1.get("pair_count"),
            "pair_table_sha256": rc1.get("pair_table_sha256"),
            "ess": rc1.get("ess"),
            "sampling_algorithm": sampling.get("algorithm"),
            "sampling_mode": training.get("sampling_mode"),
            "sampling_episode_ids": len(sampling.get("episode_ids", []))
            if isinstance(sampling.get("episode_ids"), list) else None,
            "updates": training.get("updates"),
            "batch_size": training.get("batch_size"),
            "purpose": training.get("purpose"),
            "identity_hash": value.get("identity_hash"),
            "source_archive_sha256": value.get("source_archive_sha256"),
            "source_archive_present": (run / "source.zip").is_file(),
            "status": "READ",
        })
    return found, None


def inspect_dataset_bundle(entries):
    """Audit the real bundle: family groups across splits, stats exposure, and byte integrity."""
    dataset_dirs = sorted({e.get("dataset_field") for e in entries
                           if isinstance(e.get("dataset_field"), str) and e.get("dataset_field")})
    reports = []
    for rel in dataset_dirs:
        p = Path(rel) if Path(rel).is_absolute() else LAB / rel
        if not p.is_dir():
            p = PROJECT / rel
        entry = {"dataset_field": rel, "resolved": str(p), "exists": p.is_dir()}
        if not p.is_dir():
            entry["status"] = "DATASET_DIR_ABSENT"
            reports.append(entry)
            continue
        bundle_file = p / "bundle.json"
        if not bundle_file.is_file():
            entry["status"] = "NO_BUNDLE_JSON"
            reports.append(entry)
            continue
        try:
            wrapper = json.loads(bundle_file.read_text(encoding="utf-8-sig"))
        except Exception as exc:  # noqa: BLE001
            entry["status"] = f"BUNDLE_PARSE_ERROR {type(exc).__name__}: {exc}"
            reports.append(entry)
            continue
        payload = wrapper.get("payload", {})
        entry["recorded_bundle_sha256"] = wrapper.get("sha256")
        entry["recomputed_bundle_sha256"] = hashlib.sha256(
            canonical(payload).encode()).hexdigest()
        entry["bundle_integrity"] = (entry["recorded_bundle_sha256"]
                                     == entry["recomputed_bundle_sha256"])
        entry["split_rule"] = payload.get("split_rule")
        entry["split_seed"] = payload.get("split_seed")
        entry["hold_out"] = payload.get("hold_out")
        entry["purpose"] = payload.get("purpose")
        splits = payload.get("splits") or {}
        attempts = payload.get("attempts") or []
        episodes = payload.get("episodes") or []
        stats_from = set(payload.get("stats_from") or [])
        entry["counts"] = {"episodes": len(episodes), "attempts": len(attempts),
                           "splits": {k: len(v) for k, v in sorted(splits.items())},
                           "stats_from": len(stats_from)}
        # family causality: the recorded group hash, falling back to base_seed
        membership = {}
        for episode in episodes:
            eid = episode.get("id")
            group = episode.get("group") or episode.get("base_seed")
            if eid:
                membership.setdefault(eid, group)
        for attempt in attempts:
            eid = attempt.get("episode_id") or attempt.get("id")
            if eid and eid not in membership:
                membership[eid] = attempt.get("group") or attempt.get("base_seed")
        id_to_split = {}
        for split, ids in splits.items():
            for eid in ids:
                id_to_split.setdefault(eid, split)
        by_family = {}
        for eid, group in membership.items():
            if eid in id_to_split:
                by_family.setdefault(str(group), set()).add(id_to_split[eid])
        entry["family_split_violations"] = sorted(
            {"family_group": fam, "splits": sorted(sp)} for fam, sp in by_family.items()
            if len(sp) > 1)
        entry["families_with_multiple_splits"] = len(entry["family_split_violations"])
        entry["split_membership_of_unknown_episode"] = sorted(
            eid for eid in membership if eid not in id_to_split)
        entry["stats_fit_leaks_into_test"] = sorted(stats_from & set(splits.get("test", [])))
        entry["stats_fit_leaks_into_validation"] = sorted(stats_from & set(splits.get("validation", [])))
        entry["stats_fit_total"] = len(stats_from)
        entry["attempt_fields"] = sorted({k for a in attempts for k in a})
        entry["home_attempts"] = sum(1 for a in attempts if a.get("condition") == "home")
        entry["shifted_attempts"] = sum(1 for a in attempts if a.get("condition") != "home")
        entry["attempts_with_null_base_seed"] = sum(1 for a in attempts
                                                    if a.get("base_seed") is None)
        entry["distinct_attempt_seeds"] = len({a.get("seed") for a in attempts})
        entry["episode_file_hashes_sample"] = [
            {k: v.get("sha256") for k, v in list((e.get("files") or {}).items())[:1]}
            for e in episodes[:2]]
        entry["status"] = "EPISODES_ENUMERATED"
        entry["split_admissible_by_family"] = (
            not entry["family_split_violations"] and not entry["stats_fit_leaks_into_test"]
            and not entry["split_membership_of_unknown_episode"])
        reports.append(entry)
    return reports


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    entries, discover_error = discover_real_bundle()
    bundle_reports = inspect_dataset_bundle(entries) if not discover_error else []
    real_episodes = [r for r in bundle_reports if r.get("status") == "EPISODES_ENUMERATED"]
    family_findings = [{
        "dataset": r["resolved"].replace(str(PROJECT) + "\\", "").replace(str(PROJECT) + "/", ""),
        "bundle_integrity": r.get("bundle_integrity"),
        "split_rule": r.get("split_rule"),
        "counts": r.get("counts"),
        "families_with_multiple_splits": r.get("families_with_multiple_splits"),
        "family_split_violations": r.get("family_split_violations"),
        "stats_fit_leaks_into_test": r.get("stats_fit_leaks_into_test"),
        "stats_fit_leaks_into_validation": r.get("stats_fit_leaks_into_validation"),
        "split_membership_of_unknown_episode": r.get("split_membership_of_unknown_episode"),
        "attempts_with_null_base_seed": r.get("attempts_with_null_base_seed"),
        "distinct_attempt_seeds": r.get("distinct_attempt_seeds"),
        "split_admissible_by_family": r.get("split_admissible_by_family"),
    } for r in real_episodes]
    report = {
        "schema": "lineage-audit-v1",
        "lineage_schema_fields": ["generation_queue_id", "attempt_id", "reset_seed", "base_family_id",
                                  "condition_id", "source_run", "source_trace_sha256", "accepted",
                                  "split", "exposure_roles", "task_contract_sha256"],
        "family_definition": "queue + base reset seed; a shifted attempt with its own seed is the same family",
        "synthetic_counterexamples": synthetic_counterexamples(),
        "training_manifest_entries": entries,
        "training_manifest_count": len(entries),
        "dataset_bundle_inspection": bundle_reports,
        "real_data_family_findings": family_findings,
        "real_data_lineage_status": (
            "AUDITED_ON_DISK" if real_episodes else
            f"NOT_RECONSTRUCTED: {'no bundle.json with an episode list was located' if not discover_error else discover_error}"),
        "historical_data_policy": [
            "raw historical data is never re-split to manufacture a new blind test set",
            "already exposed records stay labelled as exposed",
            "a lab-side split-by-episode-id does not by itself prove family disjointness"],
        "provenance_limits": [
            "the pair table, tau and lambda bindings recorded in a training manifest are read as written; whether the frozen calibration value actually reached every arm is verified per manifest below",
            "no episode rows were invented to fill a missing lineage field"],
    }
    lam_by_arm = {}
    for e in entries:
        if e.get("status") != "READ":
            continue
        arm = e.get("arm") or "UNRECORDED"
        lam_by_arm.setdefault(arm, set()).add(
            e.get("lam") if e.get("lam") is not None else "UNRECORDED")
    report["lambda_binding_by_arm"] = {k: sorted(str(v) for v in vals) for k, vals in lam_by_arm.items()}
    report["pair_table_by_arm"] = {
        (e.get("arm") or "UNRECORDED"): {"pair_table_sha256": e.get("pair_table_sha256"),
                                          "pair_count": e.get("pair_count"),
                                          "ess": e.get("ess"), "tau": e.get("tau")}
        for e in entries if e.get("status") == "READ"}
    uniform = report["lambda_binding_by_arm"].get("UNIFORM_CONSISTENCY", [])
    weighted = report["lambda_binding_by_arm"].get("VALIDITY_WEIGHTED", [])
    report["uniform_and_weighted_share_lambda"] = bool(uniform) and uniform == weighted
    report["sampling_algorithm_by_run"] = {
        e["run"]: {"arm": e.get("arm"), "sampling_algorithm": e.get("sampling_algorithm"),
                    "sampling_mode": e.get("sampling_mode"), "batch_size": e.get("batch_size")}
        for e in entries if e.get("status") == "READ"}
    algorithms = {}
    for e in entries:
        if e.get("status") != "READ":
            continue
        algorithms.setdefault(e.get("arm") or "UNRECORDED", set()).add(
            e.get("sampling_algorithm") or "UNRECORDED")
    report["sampling_algorithms_by_arm"] = {k: sorted(v) for k, v in algorithms.items()}
    report["arms_use_one_sampling_stream"] = len({v for vals in algorithms.values() for v in vals}) == 1
    _write(OUT / "LINEAGE_AUDIT.json", report)
    _write(OUT / "EXPOSURE_LEDGER_V2.json", {
        "schema": "exposure-ledger-v2",
        "roles": list(ROLES),
        "per_role_consumed_ids": "populated only for data a protocol actually registers; the RC1 historical exposure is recorded in LINEAGE_AUDIT.json",
        "historical_exposure": {
            "rc1_pair_table_and_calibration": "used to select lambda=3.0 for the weighted arm, therefore exposed and not claimable as unseen",
            "rc1_train_partition_episodes": "consumed by all three arms' training",
            "eval_resets_893000_893024": "consumed by the RC1 spatial matrix; a further read on the same resets is not independent"},
        "synthetic_test": report["synthetic_counterexamples"]["calibration_used_on_test_blocks"],
        "rule": "tau, lambda, threshold and pair-table selection each record their consumed IDs separately",
    })
    stats_records = build_records([
        {"id": "e1", "seed": 1, "base_seed": 1, "split": "train", "generation_queue_id": "q",
         "trace_sha256": "1" * 64},
        {"id": "e2", "seed": 2, "base_seed": 2, "split": "train", "generation_queue_id": "q",
         "trace_sha256": "2" * 64}])
    stats_inputs = {
        "records": stats_records, "train_ids": ["e1", "e2"],
        "arm_stats": {
            "PAIRED_BC": {"fitted_on_ids": {"e1", "e2"}, "physical_action_scale_m": [0.008, 0.008],
                          "scale_provenance": "train-only std with a 1e-6 floor, frozen before any arm ran"},
            "UNIFORM_CONSISTENCY": {"fitted_on_ids": {"e1", "e2"},
                                     "physical_action_scale_m": [0.008, 0.008]},
            "VALIDITY_WEIGHTED": {"fitted_on_ids": {"e1", "e2"},
                                   "physical_action_scale_m": [0.008, 0.008]}},
        "windows": {"p1": 40.0, "p2": 10.0, "p3": 10.0}}
    stats_result = stats_audit(stats_records, train_ids=stats_inputs["train_ids"],
                               arm_stats=stats_inputs["arm_stats"],
                               episode_windows=stats_inputs["windows"])
    mismatch = dict(stats_inputs["arm_stats"])
    mismatch["VALIDITY_WEIGHTED"] = dict(mismatch["VALIDITY_WEIGHTED"],
                                          physical_action_scale_m=[0.02, 0.02])
    mismatch_result = stats_audit(stats_records, train_ids=stats_inputs["train_ids"],
                                  arm_stats=mismatch, episode_windows=stats_inputs["windows"])
    leaked = stats_audit(stats_records, train_ids=["e1"], arm_stats={
        "PAIRED_BC": dict(stats_inputs["arm_stats"]["PAIRED_BC"], fitted_on_ids={"e1", "e2"})},
        episode_windows=stats_inputs["windows"])
    _write(OUT / "STATS_AUDIT.json", {
        "schema": "stats-audit-v1",
        "fixture_inputs": {"n_records": len(stats_records), "train_ids": stats_inputs["train_ids"],
                            "windows": stats_inputs["windows"]},
        "shared_scale_case": stats_result,
        "per_arm_scale_case_must_fail": mismatch_result,
        "non_train_fit_case_must_fail": leaked,
        "detection_proved": (stats_result["arms_share_one_physical_scale"]
                             and not mismatch_result["arms_share_one_physical_scale"]
                             and not leaked["statistics_fitted_on_train_only"]),
        "real_bundle_stats": [
            {"dataset": r["resolved"], "stats_from_count": r.get("counts", {}).get("stats_from"),
             "splits": r.get("counts", {}).get("splits"),
             "leaks_into_test": r.get("stats_fit_leaks_into_test"),
             "leaks_into_validation": r.get("stats_fit_leaks_into_validation")}
            for r in real_episodes],
        "rule": "two control arms must use the same physical scale; per-arm scaling cannot be claimed as one shared physical loss",
    })
    print(json.dumps({
        "training_manifests": len(entries),
        "bundle_reports": [{k: v for k, v in r.items() if k in ("dataset_field", "status", "exists")}
                           for r in bundle_reports],
        "real_data_lineage_status": report["real_data_lineage_status"][:120],
        "lambda_binding_by_arm": report["lambda_binding_by_arm"],
        "uniform_and_weighted_share_lambda": report["uniform_and_weighted_share_lambda"],
    }, ensure_ascii=False))
    return 0


def _write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False,
                              default=_fallback) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def _fallback(obj):
    if isinstance(obj, (set, frozenset)):
        return sorted(str(v) for v in obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return str(obj)


if __name__ == "__main__":
    raise SystemExit(main())
