"""Independent read-only audit of the frozen gate of L1_RC0_COHORT_REPLICATION_V2 (G00).

This module re-derives every registered statistic from the 40 per-cell gate.json
receipts and the frozen FREEZE.json directly; the emitted ANALYSIS.json is never
an input to the recomputed verdict, only a cross-check target. Every field of the
frozen gate dict must be consumed by a named evaluator or explicitly recorded as
descriptive - an unrecognized field rejects the audit instead of being skipped.
Nothing here writes into the historical run directory or mutates any byte of the
frozen artifacts.

The `require_each_seed_dG_positive` field is evaluated under an explicitly bound
semantics because no runtime text defines it:

- ``per_cohort_seed``: all four pre-registered ``dG_per_cohort_seed`` values are
  positive. This is the only seed-level dG quantity registered before any result
  existed (frozen ``primary_estimand``).
- ``cross_cohort_seed_mean``: the per-seed means across cohorts are positive.
  No pre-freeze text registers this aggregation; it exists only as a probe.

Both are computed and reported; a caller must bind exactly one, and the binding
decision is recorded in the addendum, not chosen here.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

SHIFTED_CONDITIONS = ("joint_x_m020", "joint_x_p020", "joint_y_m020", "joint_y_p020")
CONDITIONS = ("home",) + SHIFTED_CONDITIONS
COHORTS = ("queue_a", "queue_b")
ARMS = ("ABS", "EE_REL")
OPTIMIZER_SEEDS = (4421, 4422)

#: Gate fields with a named evaluator. Anything else in the frozen gate dict
#: must be listed in DESCRIPTIVE_GATE_FIELDS or the audit is rejected.
EVALUATED_GATE_FIELDS = frozenset({
    "mean_dG_min_pp",
    "require_each_cohort_mean_dG_positive",
    "require_each_seed_dG_positive",
    "mean_dH_min_pp",
    "min_common_valid_per_cell",
    "cap_hours",
})
DESCRIPTIVE_GATE_FIELDS = frozenset({"unit", "note"})

EACH_SEED_SEMANTICS = ("per_cohort_seed", "cross_cohort_seed_mean")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def plan_members(cfg):
    """40 registered (cohort, arm, optimizer_seed, condition) tuples from the freeze."""
    members = []
    for window in cfg["evaluation"]["windows"]:
        for arm in cfg["arms"]:
            for condition in cfg["evaluation"]["conditions"]:
                members.append((window["cohort"], arm, window["optimizer_seed"], condition))
    return members


def cell_dir(run_root, cohort, arm, seed, condition):
    return Path(run_root) / f"eval_{cohort}_{arm}_seed{seed}_{condition}"


def read_cell_gates(run_root, cfg):
    """Read the 40 per-cell gate receipts. Returns (rates, incomplete).

    rates maps (cohort, arm, seed, condition) -> receipt dict; every consumed
    cell must carry verdict PASS, so a missing or non-PASS receipt lands in
    ``incomplete`` and can never be counted as a policy failure.
    """
    rates, incomplete = {}, []
    for member in plan_members(cfg):
        cohort, arm, seed, condition = member
        path = cell_dir(run_root, cohort, arm, seed, condition) / "gate.json"
        if not path.is_file():
            incomplete.append({"cell": member, "detail": "no gate.json"})
            continue
        gate = read_json(path)
        if gate.get("verdict") != "PASS":
            incomplete.append({"cell": member, "detail": f"verdict {gate.get('verdict')!r}"})
            continue
        rates[member] = {
            "valid": int(gate["valid"]),
            "successes": int(gate["successes"]),
            "rate": int(gate["successes"]) / int(gate["valid"]),
            "excluded_initial_successes": len(gate.get("excluded_reset_seeds") or []),
        }
    return rates, incomplete


def recompute(rates, cfg):
    """Registered pooling: per model per condition, then the four shifted means,
    then optimizer seeds within a cohort, then cohorts. Every consumed cell keeps
    its own denominator."""
    per_model = {}
    for cohort in cfg["cohorts"]:
        for arm in cfg["arms"]:
            for seed in (w["optimizer_seed"] for w in cfg["evaluation"]["windows"]
                         if w["cohort"] == cohort):
                shifted = [rates.get((cohort, arm, seed, c)) for c in SHIFTED_CONDITIONS]
                home = rates.get((cohort, arm, seed, "home"))
                if any(s is None for s in shifted) or home is None:
                    continue
                per_model[f"{cohort}_{arm}_{seed}"] = {
                    "G": sum(s["rate"] for s in shifted) / len(shifted),
                    "H": home["rate"],
                    "per_condition": {c: rates[(cohort, arm, seed, c)]["rate"]
                                      for c in CONDITIONS},
                }
    cohorts = {}
    for cohort in cfg["cohorts"]:
        ds, dh, seeds = {}, {}, sorted({w["optimizer_seed"] for w in
                                        cfg["evaluation"]["windows"]
                                        if w["cohort"] == cohort})
        for seed in seeds:
            key_t, key_c = f"{cohort}_EE_REL_{seed}", f"{cohort}_ABS_{seed}"
            if key_t in per_model and key_c in per_model:
                ds[seed] = 100 * (per_model[key_t]["G"] - per_model[key_c]["G"])
                dh[seed] = 100 * (per_model[key_t]["H"] - per_model[key_c]["H"])
        ordered = [ds[s] for s in seeds if s in ds]
        ordered_h = [dh[s] for s in seeds if s in dh]
        cohorts[cohort] = {
            "mean_dG_pp": sum(ordered) / len(ordered) if ordered else None,
            "mean_dH_pp": sum(ordered_h) / len(ordered_h) if ordered_h else None,
            "n_seed_pairs": len(ordered),
            "per_seed_dG_pp": ordered,
            "per_seed_dH_pp": ordered_h,
            "per_seed_dG_by_seed": ds,
        }
    cohort_means = [v["mean_dG_pp"] for v in cohorts.values() if v["mean_dG_pp"] is not None]
    cohort_home = [v["mean_dH_pp"] for v in cohorts.values() if v["mean_dH_pp"] is not None]
    seeds_all = sorted({w["optimizer_seed"] for w in cfg["evaluation"]["windows"]})
    per_seed_across_cohorts = {}
    for seed in seeds_all:
        vals = [v["per_seed_dG_by_seed"][seed] for v in cohorts.values()
                if seed in v["per_seed_dG_by_seed"]]
        per_seed_across_cohorts[str(seed)] = sum(vals) / len(vals) if vals else None
    return {
        "per_model": per_model,
        "cohorts": cohorts,
        "per_cohort_seed_dG_pp": {
            cohort: cohorts[cohort]["per_seed_dG_pp"] for cohort in cfg["cohorts"]},
        "per_seed_mean_across_cohorts_dG_pp": per_seed_across_cohorts,
        "primary_mean_dG_pp": sum(cohort_means) / len(cohort_means) if cohort_means else None,
        "primary_mean_dH_pp": sum(cohort_home) / len(cohort_home) if cohort_home else None,
    }


def campaign_active_seconds(run_root, cfg):
    """Sum per-job elapsed.json seconds over the registered train and eval jobs.
    Missing ledgers are returned as UNKNOWN entries, never as zero."""
    train_jobs, eval_jobs, unknown = 0.0, 0.0, []
    for window in cfg["evaluation"]["windows"]:
        for arm in cfg["arms"]:
            train_dir = Path(run_root) / f"train_{window['cohort']}_{arm}_seed{window['optimizer_seed']}"
            elapsed = train_dir / "elapsed.json"
            if elapsed.is_file():
                train_jobs += float(read_json(elapsed)["seconds"])
            else:
                unknown.append(train_dir.name)
    for member in plan_members(cfg):
        elapsed = cell_dir(run_root, *member) / "elapsed.json"
        if elapsed.is_file():
            eval_jobs += float(read_json(elapsed)["seconds"])
        else:
            unknown.append(cell_dir(run_root, *member).name)
    total = train_jobs + eval_jobs
    return {"train_seconds": train_jobs, "evaluation_seconds": eval_jobs,
            "total_seconds": total, "total_hours": total / 3600.0,
            "unknown_ledger_jobs": unknown}


def evaluate_gate(gate, stats, rates, campaign_hours, each_seed_semantics):
    """Consume every frozen gate field under one explicitly bound each_seed
    semantics. Returns per-field verdicts plus the audit-level acceptance."""
    if each_seed_semantics not in EACH_SEED_SEMANTICS:
        raise ValueError(f"each_seed_semantics must be one of {EACH_SEED_SEMANTICS}")
    fields, unknown = [], sorted(set(gate) - EVALUATED_GATE_FIELDS - DESCRIPTIVE_GATE_FIELDS)
    for name in sorted(EVALUATED_GATE_FIELDS & set(gate)):
        value = gate[name]
        if name == "mean_dG_min_pp":
            observed = stats["primary_mean_dG_pp"]
            ok = observed is not None and observed >= value
        elif name == "require_each_cohort_mean_dG_positive":
            observed = {c: v["mean_dG_pp"] for c, v in stats["cohorts"].items()}
            ok = all(v is not None and v > 0 for v in observed.values()) and bool(observed)
        elif name == "require_each_seed_dG_positive":
            if each_seed_semantics == "per_cohort_seed":
                observed = stats["per_cohort_seed_dG_pp"]
                flat = [x for seq in observed.values() for x in seq]
            else:
                observed = stats["per_seed_mean_across_cohorts_dG_pp"]
                flat = list(observed.values())
            ok = bool(flat) and all(x is not None and x > 0 for x in flat)
        elif name == "mean_dH_min_pp":
            observed = stats["primary_mean_dH_pp"]
            ok = observed is not None and observed >= value
        elif name == "min_common_valid_per_cell":
            observed = {"/".join(map(str, k)): v["valid"] for k, v in rates.items()}
            ok = bool(observed) and all(v >= value for v in observed.values())
        elif name == "cap_hours":
            observed = campaign_hours
            ok = observed is not None and observed < value
        else:  # pragma: no cover - EVALUATED_GATE_FIELDS is exhaustive
            raise AssertionError(name)
        fields.append({"field": name, "required": value, "observed": observed,
                       "passed": bool(ok)})
    floor_ok = (bool(rates) and all(v["valid"] >= gate["min_common_valid_per_cell"]
                                    for v in rates.values()))
    return {
        "each_seed_semantics": each_seed_semantics,
        "field_results": fields,
        "descriptive_fields_recorded": sorted(set(gate) & DESCRIPTIVE_GATE_FIELDS),
        "unknown_gate_fields": unknown,
        "per_cell_floor_met": floor_ok,
        "full_gate_pass": (not unknown and all(f["passed"] for f in fields)),
    }


def reconstructed_verdict(gate, stats, rates, incomplete, campaign_hours,
                          each_seed_semantics):
    """The registered verdict ladder with the seed field actually consumed."""
    if incomplete:
        return "TECHNICALLY_INADMISSIBLE" if rates else "INCOMPLETE"
    full = evaluate_gate(gate, stats, rates, campaign_hours, each_seed_semantics)
    if full["full_gate_pass"]:
        return "POSITIVE_DEV_REPLICATION"
    if stats["primary_mean_dG_pp"] is not None and stats["primary_mean_dG_pp"] > 0 \
            and not full["per_cell_floor_met"]:
        return "TECHNICALLY_INADMISSIBLE"
    if stats["primary_mean_dH_pp"] is not None and stats["primary_mean_dH_pp"] < 0:
        return "OBSERVED_HOME_TRADEOFF"
    return "CLOSE_REPLICATION_AT_THIS_VERSION"


def audit(run_root, freeze_path, analysis_path=None, each_seed_semantics="per_cohort_seed"):
    """Full read-only audit of one run directory. Never writes."""
    freeze = read_json(freeze_path)
    cfg = freeze["config"]
    rates, incomplete = read_cell_gates(run_root, cfg)
    stats = recompute(rates, cfg)
    ledger = campaign_active_seconds(run_root, cfg)
    gate = cfg["gate"]
    gate_audit = evaluate_gate(gate, stats, rates, ledger["total_hours"], each_seed_semantics)
    crosscheck = None
    if analysis_path is not None:
        emitted = read_json(analysis_path)
        crosscheck = {
            "primary_mean_dG_pp_recomputed_vs_emitted": [
                stats["primary_mean_dG_pp"], emitted.get("primary_mean_dG_pp")],
            "primary_mean_dH_pp_recomputed_vs_emitted": [
                stats["primary_mean_dH_pp"], emitted.get("primary_mean_dH_pp")],
            "emitted_verdict": emitted.get("verdict"),
            "rate_cells_recomputed": len(rates),
            "rate_cells_emitted": len(emitted.get("rates") or {}),
            "rates_identical": all(
                _rate_equal(rates.get(_parse_key(k)), v)
                for k, v in (emitted.get("rates") or {}).items()),
            "all_emitted_cells_recomputed": all(
                _parse_key(k) in rates for k in (emitted.get("rates") or {})),
        }
    return {
        "schema": "rc0-gate-audit-v1",
        "run_root": str(run_root),
        "freeze_path": str(freeze_path),
        "protocol": cfg["protocol"],
        "protocol_digest": freeze["protocol_digest"],
        "input_sha256": {
            "FREEZE.json": sha256_file(freeze_path),
            "ANALYSIS.json": (sha256_file(analysis_path)
                              if analysis_path is not None else None),
        },
        "plan_members": len(plan_members(cfg)),
        "cells_consumed": sorted("/".join(map(str, k)) for k in rates),
        "cells_incomplete": [{"cell": list(c), "detail": d} for c, d in incomplete],
        "recomputed": stats,
        "campaign_ledger": ledger,
        "gate_audit": gate_audit,
        "reconstructed_verdict": reconstructed_verdict(
            gate, stats, rates, incomplete, ledger["total_hours"], each_seed_semantics),
        "crosscheck_vs_emitted_analysis": crosscheck,
    }


def _parse_key(key):
    cohort, arm, seed, condition = key.split("|")
    return (cohort, arm, int(seed), condition)


def _rate_equal(a, b):
    if a is None:
        return False
    return (a["valid"] == b["valid"] and a["successes"] == b["successes"]
            and abs(a["rate"] - b["rate"]) < 1e-12
            and a["excluded_initial_successes"] == b["excluded_initial_successes"])
