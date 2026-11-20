"""B2-0: read archived CubePlace Truth without loading a policy or simulator.

Run from the project root with --out reports/branch2_cubelift_<new timestamp>.
Outputs are exclusive; original runs, gates and task definitions stay untouched.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import types
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "extensions/manipulation_lab"
P02 = LAB / ".runtime/control/operations/20261010_140459_placement_4e85dc1b"
P03 = LAB / ".runtime/control/operations/20261010_163715_ablation_b46149b3"
UNITS = ("B_886101_baseline", "B_886102_baseline")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def relative(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def contained(path):
    path = Path(path).resolve()
    if not path.is_relative_to(LAB.resolve()):
        raise ValueError("Input escapes manipulation_lab")
    return path


def stages(arrays, module, spec):
    """Frame 0 is reset; update only frames 1..n, as the original runner did."""
    n = len(arrays["time"]) - 1
    lift = module.SuccessTracker(replace(spec, task="cube_lift"))
    place = module.SuccessTracker(spec)
    first = dict.fromkeys(("bilateral_contact", "off_table", "height_reached", "stable_lift"))
    witnesses = []
    max_streak = 0
    for i in range(1, n + 1):
        truth = module.Truth(**{k: arrays[k][i] for k in module.Truth.__dataclass_fields__})
        lift.update(truth)
        place.update(truth)
        events = {"bilateral_contact": bool(truth.fixed_contact and truth.moving_contact),
                  "off_table": not bool(truth.table_contact),
                  "height_reached": bool(truth.object_pose[2] >= spec.cube_half_size + spec.lift_height),
                  "stable_lift": bool(lift.success)}
        max_streak = max(max_streak, lift.stable_steps)
        for key, happened in events.items():
            if happened and first[key] is None:
                first[key] = i
                if key == "stable_lift":
                    width = math.ceil(spec.stable_seconds * spec.control_hz)
                    witnesses = list(range(i - width + 1, i + 1))
    return first, witnesses, max_streak, place


def main(out):
    out = out.resolve()
    if not out.is_relative_to((ROOT / "reports").resolve()):
        raise ValueError("Output must be inside project reports")
    out.mkdir(parents=True, exist_ok=False)
    inventory = {}

    def register(path, expected=None):
        path = Path(path).resolve()
        actual = sha(path)
        inventory[relative(path)] = {"sha256": actual, "bytes": path.stat().st_size}
        if expected is not None and actual != expected:
            raise ValueError("Checksum mismatch: " + relative(path))
        return actual

    p02 = read(P02 / "request.json")["plan"]
    p03 = read(P03 / "request.json")["plan"]
    for op in (P02, P03):
        register(op / "request.json")
        rm = read(op / "results/RESULTS_MANIFEST.json")
        register(op / "results/RESULTS_MANIFEST.json")
        register(op / "results/EPISODES.csv", rm["files"]["EPISODES.csv"])
        if "plan_sha256" in rm:
            assert digest(read(op / "request.json")["plan"]) == rm["plan_sha256"]
    assert register(P02 / "results/RESULTS_MANIFEST.json") == p03["closed_P02_results_manifest_sha256"]
    assert digest(p02) == p03["closed_P02_plan_sha256"]
    csvs = {name: list(csv.DictReader((op / "results/EPISODES.csv").open(encoding="utf-8-sig")))
            for name, op in (("P02", P02), ("P03", P03))}
    rows, audits, initial = [], [], {}
    for unit_id in UNITS:
        unit = next(u for u in p02["units"] if u["id"] == unit_id)
        run = contained(LAB / unit["run"])
        manifest = read(run / "manifest.json")
        register(run / "manifest.json")
        ident = manifest["identity"]
        assert digest(ident) == manifest["identity_hash"]
        assert ident["source"] == "student_act" and ident["placement_feedback"]["mode"] == "baseline"
        assert not ident.get("terminal_residual")
        register(run / "source.zip", manifest["source_archive_sha256"])
        with zipfile.ZipFile(run / "source.zip") as z:
            archive_checks = {}
            for name, expected in ident["files"].items():
                actual = hashlib.sha256(z.read(name)).hexdigest()
                assert actual == expected, name
                archive_checks[name] = actual
            spec_bytes = z.read("src/manipulation_lab/specs.py")
            module_name = "b2_frozen_specs_" + unit_id
            module = types.ModuleType(module_name)
            sys.modules[module_name] = module
            exec(compile(spec_bytes, str(run / "source.zip/specs.py"), "exec"), module.__dict__)
            sources = {n: z.read("src/manipulation_lab/" + n).decode() for n in
                       ("specs.py", "env.py", "runner.py", "evaluation.py")}
        checkpoint = contained(ident["checkpoint_path"])
        register(checkpoint / "state.pt", ident["checkpoint_sha256"])
        register(checkpoint / "checkpoint.json", ident["checkpoint_receipt_sha256"])
        spec = module.TaskSpec(**ident["spec"])
        assert spec.task == "cube_place" and spec.control_hz == 10
        assert math.ceil(spec.stable_seconds * spec.control_hz) == 5
        job_rows = []
        for job in manifest["jobs"]:
            idx, seed = job["index"], job["seed"]
            row = {"unit": unit_id, "model_seed": unit_id.split("_")[1], "root": seed,
                   "parent_episode": relative(run / "episodes" / f"{idx:03d}"),
                   "original_task": spec.task, "original_split": "development",
                   "original_purpose": ident["purpose"], "checkpoint": relative(checkpoint),
                   "checkpoint_sha256": ident["checkpoint_sha256"],
                   "original_identity_hash": manifest["identity_hash"],
                   "spec_sha256": ident["files"]["src/manipulation_lab/specs.py"],
                   "source_archive_sha256": manifest["source_archive_sha256"],
                   "first_drop_frame": "UNKNOWN", "first_drop_sim_time": "UNKNOWN",
                   "drop_missing_reason": "No frozen unintentional-drop field or operational definition in original trace/TaskSpec; planned release/descent is not a drop.",
                   "status": "UNKNOWN", "missing_reason": "", "reused_by_P03": True}
            try:
                ep = run / "episodes" / f"{idx:03d}"
                receipt = read(ep / "episode.json")
                register(ep / "episode.json")
                assert receipt["seed"] == seed and receipt["index"] == idx
                assert receipt["identity"] == manifest["identity_hash"]
                trace_hash = register(ep / "trace.npz", receipt["trace_sha256"])
                matching = {}
                for name, records in csvs.items():
                    selected = [r for r in records if r["unit"] == unit_id and int(r["seed"]) == seed]
                    assert len(selected) == 1, (name, unit_id, seed, "missing/duplicate CSV")
                    matching[name] = selected[0]
                    assert contained(selected[0]["trace"]) == ep / "trace.npz"
                    assert selected[0]["trace_sha256"] == trace_hash
                    assert int(selected[0]["actions"]) == receipt["steps"]
                    assert (selected[0]["lift"] == "True") == receipt["lifted"]
                    assert (selected[0]["success"] == "True") == receipt["success"]
                    assert int(selected[0]["overrides"]) == receipt["feedback_overrides"] == 0
                with np.load(ep / "trace.npz", allow_pickle=False) as blob:
                    # RGB is hashed as part of the original binary, never materialized here.
                    keys = {"time", "action", "phase", "observation.state", "proposed_action", "feedback_override",
                            *module.Truth.__dataclass_fields__}
                    arrays = {k: blob[k] for k in keys}
                    trace_fields = blob.files
                n = receipt["steps"]
                assert arrays["action"].shape == (n, 4)
                assert arrays["observation.state"].shape == (n + 1, 6)
                for key in ("time", *module.Truth.__dataclass_fields__):
                    assert len(arrays[key]) == n + 1
                    assert np.isfinite(arrays[key]).all()
                for key in ("object_pose", "goal_pose", "ee_pose"):
                    assert arrays[key].shape == (n + 1, 7)
                assert np.isfinite(arrays["action"]).all() and (abs(arrays["action"]) <= 1).all()
                np.testing.assert_array_equal(arrays["action"], arrays["proposed_action"])
                assert not arrays["feedback_override"].any()
                np.testing.assert_allclose(arrays["time"], np.arange(n + 1) / spec.control_hz, rtol=0, atol=1e-12)
                first, witness, max_streak, place = stages(arrays, module, spec)
                assert place.lifted == receipt["lifted"] and place.success == receipt["success"]
                state = receipt["initial_state"]
                assert digest(state["state"]) == state["settled_state_sha256"]
                recipe = next(r for r in p02["initial_states"] if r["seed"] == seed)
                assert digest(recipe) == state["recipe_sha256"]
                np.testing.assert_array_equal(arrays["object_pose"][0], state["state"]["object_pose"])
                np.testing.assert_array_equal(arrays["goal_pose"][0], state["state"]["goal_pose"])
                pair_key = str(seed)
                if pair_key in initial:
                    assert initial[pair_key] == state["settled_state_sha256"]
                initial[pair_key] = state["settled_state_sha256"]
                for event, frame in first.items():
                    row["first_" + event + "_frame"] = "NOT_OBSERVED" if frame is None else frame
                    row["first_" + event + "_sim_time"] = "NOT_OBSERVED" if frame is None else float(arrays["time"][frame])
                row.update(status="VALID", steps=n, trace_sha256=trace_hash,
                           initial_state_sha256=state["settled_state_sha256"],
                           recipe_sha256=state["recipe_sha256"], original_csv_lifted=receipt["lifted"],
                           original_cubeplace_success=receipt["success"], termination=receipt["termination"],
                           error=receipt["error"], stable_lift_first_hit=bool(witness),
                           stable_witness_frames=",".join(map(str, witness)), max_stable_streak=max_streak,
                           stable_required_frames=5,
                           csv_lift_vs_stable_difference=bool(receipt["lifted"]) != bool(witness))
                if witness:
                    assert len(witness) == 5 and witness[-1] <= n and witness[0] >= 1
                job_rows.append({"root": seed, "trace_fields": trace_fields, "events": first,
                                 "stable_witness_frames": witness, "cubeplace_tracker": place.state()})
            except (OSError, KeyError, ValueError, AssertionError, zipfile.BadZipFile) as exc:
                row["missing_reason"] = f"{type(exc).__name__}: {exc}"
            rows.append(row)
        audits.append({"unit": unit_id, "original_spec": spec.to_dict(),
                       "derived_spec": replace(spec, task="cube_lift").to_dict(),
                       "archive_member_hashes": archive_checks, "episodes": job_rows,
                       "drop_definition": "UNKNOWN", "drop_search_scope": list(sources),
                       "source_mentions_drop": {n: [i + 1 for i, line in enumerate(t.splitlines()) if "drop" in line.lower()]
                                                for n, t in sources.items()}})
    assert len(rows) == 20 and len(initial) <= 10
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (out / "STAGE_TABLE.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for unit_id in UNITS:
        selected = [r for r in rows if r["unit"] == unit_id]
        valid = [r for r in selected if r["status"] == "VALID"]
        summary[unit_id] = {"registered": len(selected), "valid": len(valid), "unknown": len(selected) - len(valid),
                            "bilateral": sum(r["first_bilateral_contact_frame"] != "NOT_OBSERVED" for r in valid),
                            "off_table": sum(r["first_off_table_frame"] != "NOT_OBSERVED" for r in valid),
                            "height": sum(r["first_height_reached_frame"] != "NOT_OBSERVED" for r in valid),
                            "stable_lift": sum(r["stable_lift_first_hit"] for r in valid),
                            "csv_lifted": sum(r["original_csv_lifted"] for r in valid),
                            "cubeplace_success": sum(r["original_cubeplace_success"] for r in valid),
                            "csv_lift_vs_stable_difference": sum(r["csv_lift_vs_stable_difference"] for r in valid),
                            "terminations": {t: sum(r["termination"] == t for r in valid) for t in sorted({r["termination"] for r in valid})}}
    result = {"schema": 1, "task": "B2-0", "observed_utc": datetime.now(timezone.utc).isoformat(),
              "registered": 20, "paired_development_roots": len(initial), "summary": summary,
              "new_controls": 0, "new_physics_steps": 0, "new_renders": 0,
              "new_training_updates": 0, "loaded_policy": False, "loaded_simulator": False,
              "drop_status": "UNKNOWN", "audit": audits,
              "scope": "Retrospective CubePlace prefixes, not independent CubeLift evaluation or confirmation"}
    for name, value in (("RECOMPUTATION.json", result), ("SOURCE_MANIFEST.json", {"schema": 1, "files": inventory,
                        "analysis_sha256": sha(Path(__file__)), "registered_units": list(UNITS),
                        "original_split_evidence": "P02 request plan primary/development_signal and P03 reuse; development reset roots, not dataset test episodes",
                        "event_clock": "Original trace time = accepted control index / 10; frame0 reset excluded from tracker updates",
                        "immutable_source_check": "Full archived members and binary trace hashes; checkpoint bytes hashed, never deserialized"})):
        with (out / name).open("x", encoding="utf-8") as f:
            json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write("\n")
    print(json.dumps({"out": relative(out), "summary": summary}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
