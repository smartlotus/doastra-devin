"""Root-owned finite native qualification, using the accepted private Save route."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "supervision_readout"))
import contract_entry as launcher

ROOT, TASK, base = launcher.ROOT, launcher.TASK, launcher.base
RUNTIME = ROOT / ".runtime/ab_b_local_20261110/native_calibration_qualification_001"
LR = ROOT / ".runtime/ab_b_local_20261110/learning_rate_probe_001"


def configure():
    launcher.configure()
    base.transport.B02A = RUNTIME.relative_to(ROOT)


def wrapper_source():
    source = launcher.wrapper_source()
    replacements = {
        "run_module('ab_b.supervision_cloud'": "run_module('ab_b.native_cloud'",
        "SUPERVISION_READOUT_INCOMPLETE": "NATIVE_CALIBRATION_INCOMPLETE",
        'and not path.name.endswith("_TRACE.jsonl")':
            'and not path.name.endswith(("_TRACE.jsonl", "_PHYSICS.jsonl"))',
    }
    for old, new in replacements.items():
        if source.count(old) != (2 if old == "SUPERVISION_READOUT_INCOMPLETE" else 1):
            raise ValueError("accepted native wrapper template changed: "+old)
        source = source.replace(old, new)
    return source


def source_texts():
    return {name: path.read_text(encoding="utf8") for name, path in base.source_paths(ROOT).items()} | {
        "native_loader.py": (HERE / "native_loader.py").read_text(encoding="utf8"),
        "native_cloud.py": (HERE / "native_worker.py").read_text(encoding="utf8")}


def models_manifest():
    previous = base.read(LR / "CONTRACT_FROZEN.json")
    compact_path = LR / "shard_01/drive_relay/AB_B_B02A_RESULT.json"
    acceptance_path = LR / "shard_01/ARCHIVE_ACCEPTANCE.json"
    compact, accepted = (base.read(p) for p in (compact_path, acceptance_path))
    independent_path = HERE.parent / "learning_rate_probe/LR_INDEPENDENT_001.json"
    independent = base.read(independent_path)
    if (not (compact["contract_id"] == previous["contract_id"] == accepted["contract_id"] == independent["contract_id"])
            or independent["status"] != "LOWER_RATE_INDEPENDENT_PASS"
            or compact["status"] != "COMPLETE" or compact["failure"] is not None or compact["pending"] is not None
            or accepted["provider_readback"] != "FULL_BYTE_SHA256_PASS"
            or accepted["compact_result"] != base.proof(compact_path)
            or independent["compact_proof"] != base.proof(compact_path)
            or any(compact["archive"][k] != accepted["uploaded"][k] for k in ("bytes", "sha256"))):
        raise ValueError("accepted fixed lower-rate source is not fully bound")
    matrix_path = HERE.parent / "FULL_MATRIX_001.json"
    if base.proof(matrix_path) != previous["parent_matrix_proof"]:
        raise ValueError("actual original parent matrix bytes changed")
    rows = {r["id"]: r for r in compact["endpoint_doses"]}
    audited = {r["id"]: r for r in independent["endpoint_doses"]}
    sources, children = [], []
    for source in previous["readout_sources"]:
        parents = []
        for original in source["endpoints"]:
            if original["arm"] != "FTE256":
                continue
            row, audit = rows[original["id"]], audited[original["id"]]
            suffix = "s1" if original["seed"] == 954111001 else "s2"
            binding = row["training"]["child_binding"]
            checkpoint = audit["child_checkpoints"][-1]["checkpoint"]
            if (row["status"] != audit["status"] or row["status"] != "COMPLETE"
                    or row["dose_points"][-1]["checkpoint"] != checkpoint
                    or [p["cumulative_updates"] for p in row["dose_points"]] != [1000, 1250, 1500]
                    or any(a["fit"] != b["fit"] for a, b in zip(row["dose_points"], audit["dose_points"]))):
                raise ValueError("fixed source child or fit differs")
            parent = dict(id="parent-"+suffix, source_endpoint_id=original["id"], arm="FTE256", seed=original["seed"],
                          role="parent", checkpoint_member=original["training"]["checkpoint_path"].replace("/", "__"),
                          checkpoint=original["checkpoint"], checkpoint_schema="ab-b-bottleneck-training-v1",
                          expected_binding=binding["parent_binding"], frozen_fingerprint=original["frozen_fingerprint"],
                          final_fit=row["dose_points"][0]["fit"])
            parents.append(parent)
            children.append(dict(id="candidate-"+suffix, source_endpoint_id=original["id"], arm="FTE256", seed=original["seed"],
                                 role="candidate", checkpoint_member=checkpoint["path"].replace("/", "__"),
                                 checkpoint={k: checkpoint[k] for k in ("bytes", "sha256")},
                                 checkpoint_schema=checkpoint["schema"], expected_binding=binding,
                                 frozen_fingerprint=original["frozen_fingerprint"], final_fit=row["dose_points"][-1]["fit"]))
        if parents:
            sources.append(dict(source_contract_id=source["source_contract_id"], archive=source["archive"],
                                kernel_source=source["kernel_source"], models=parents))
    sources.append(dict(source_contract_id=previous["contract_id"], archive=compact["archive"],
                        kernel_source=accepted["compute"]["ref"]+"/1", models=children))
    return previous, dict(sources=sources, provenance=dict(original_matrix=base.proof(matrix_path),
        lower_rate_frozen=base.proof(LR / "CONTRACT_FROZEN.json"), lower_rate_acceptance=base.proof(acceptance_path),
        lower_rate_compact=base.proof(compact_path), lower_rate_independent=base.proof(independent_path)))


def freeze():
    if RUNTIME.exists() or (ROOT / "STOP").exists():
        raise RuntimeError("preserve existing runtime or STOP; do not refreeze")
    previous, manifest = models_manifest()
    inherited = ("teacher_manifest_sha256", "teacher_sha256", "environment_manifest_sha256", "native_environment",
                 "native_packet", "mujoco_library_sha256", "heads_manifest_sha256", "so100_files", "head_files",
                 "teacher_files", "encoder_tensor_sha256", "accelerator", "min_free_bytes", "action_bounds_m",
                 "B01_acceptance", "input_manifest_sha256", "expected_feature_extraction", "sources")
    spec = {key: previous[key] for key in inherited}
    texts = source_texts()
    if any(sha256(texts[k].encode()).hexdigest() != previous["sources_sha256"][k]
           for k in base.source_paths(ROOT)):
        raise ValueError("accepted scientific/native production sources changed")
    qualification = ROOT / ".runtime/ab_b_local_20261110/bottleneck_qualification_003"
    q = base.read(qualification / "shard_01/drive_relay/AB_B_B02A_RESULT.json")
    physical = {r["physical_root_sha256"] for r in q["qualification"]["native_timing"]["rows"]}
    if len(physical) != 1 or q["status"] != "BOTTLENECK_REAL_GPU_QUALIFICATION_PASS":
        raise ValueError("existing engineering physical root unqualified")
    limits = dict(controls=72, physics_steps=3600, teacher_queries=0, teacher_nfe=0,
                  fte_queries=20, native_policy_queries=16, resets=6, optimizer_updates=0)
    spec.update(schema="ab-b-native-calibration-qualification-frozen-v1", mode="qualification", execution_enabled=True,
                purpose="Qualify fixed parent/child loading and observational native diagnostics before24fresh development episodes",
                authorization_source="USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016",
                independent_budget="New360active/420lease rehearsal only; closed8h/dose/LR budgets stay closed",
                compiled_utc=datetime.now(timezone.utc).isoformat(),
                cloud_ref="lotus30/doastra-ab-b-native-loader-qual-20261112-001",
                models_manifest=manifest, kernel_sources=[s["kernel_source"] for s in manifest["sources"]],
                engineering_reset_seed=930011201, engineering_physical_root_sha256=next(iter(physical)),
                engineering_qualification_compact=base.proof(qualification / "shard_01/drive_relay/AB_B_B02A_RESULT.json"),
                sentinel_action_m=[.2325, 0.], render_vendor="Mesa", serving_parity_window_index=0,
                expected_endpoint_count=4, expected_windows_per_endpoint=1168, batch_size=16,
                forbidden_reset_sha256=[], limits=limits,
                shards=[dict(id=1, active_seconds=360, lease_seconds=420, archive_cap_bytes=32*1024**2,
                             endpoint_ids=["parent-s1", "parent-s2", "candidate-s1", "candidate-s2"], limits=limits)],
                sources_sha256={k: sha256(v.encode()).hexdigest() for k,v in texts.items()},
                wrapper_sha256=sha256(wrapper_source().encode()).hexdigest(),
                stop_conditions=["Any source, model, full prediction, native or observer mismatch", "STOP or finite deadline",
                                 "Preserve all policy refusals/early successes/technical unknowns, no replay or new roots"],
                selection="Allfourfixedendpoints; oldengineeringrootonly;0newtraining/teacher/freshroots")
    raw = json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()
    if len(raw) >= 48*1024:
        raise ValueError("native qualification exceeds accepted private relay contract bound")
    spec["contract_id"] = sha256(raw).hexdigest()
    RUNTIME.mkdir()
    base.write(RUNTIME / "CONTRACT_FROZEN.json", spec)
    return dict(status="NATIVE_REHEARSAL_FROZEN", contract_id=spec["contract_id"], bytes=len(raw))


def operation(name):
    configure()
    if name == "freeze":
        return freeze()
    spec = base.read(RUNTIME / "CONTRACT_FROZEN.json")
    raw = json.dumps({k:v for k,v in spec.items() if k != "contract_id"}, sort_keys=True, separators=(",", ":")).encode()
    if sha256(raw).hexdigest() != spec["contract_id"]:
        raise ValueError("native frozen digest differs")
    if name == "prepare":
        return launcher.prepare(spec, folder=RUNTIME, module_texts=source_texts(), wrapper_text=wrapper_source())
    if name == "bind-relay":
        return base.transport.bind_relay(ROOT, spec, RUNTIME, "e74fae5602e6261253e4d8cd6471a60b20ebe5e9")
    relay = base.transport.relay_module(ROOT)
    with relay.writer(RUNTIME / "control_shard_01"):
        if name == "submit":
            return launcher.submit(spec, folder=RUNTIME)
        if name == "publish":
            return base.transport.publish_shard(ROOT, spec, 1, RUNTIME / "shard_01", True)
        if not (RUNTIME / "shard_01/drive_relay/TRANSFER_ATTEMPT.json").exists():
            sys.path.insert(0, str(HERE.parent))
            import watch_formal
            return watch_formal.read_once(RUNTIME / "shard_01")
        return base.transport.observe_shard(ROOT, spec, 1, RUNTIME / "shard_01")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("freeze", "prepare", "bind-relay", "submit", "publish", "observe"))
    print(json.dumps(operation(parser.parse_args().operation), indent=2))
