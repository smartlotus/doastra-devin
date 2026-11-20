"""Collect the exact frozen objects a Stage06 replication would bind to."""
import json
from pathlib import Path
import sys

LAB = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(LAB / "src"))
from manipulation_lab.storage import digest, file_hash                      # noqa: E402

rows = []
for run in sorted((LAB / "runs/evaluation").glob("*d1_pool*_home_20260928_001")):
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8-sig"))
    ident = manifest["identity"]
    checkpoint = Path(ident["checkpoint_path"])
    state = checkpoint / "state.pt"
    rows.append({
        "closed_evaluation_run": run.name,
        "policy": run.name.replace("d1_d1_", "").replace("_home_20260928_001", ""),
        "train_step": ident["train_step"],
        "checkpoint_path": str(checkpoint.relative_to(LAB)).replace("\\", "/"),
        "checkpoint_present": checkpoint.is_dir(),
        "state_pt_present": state.is_file(),
        "checkpoint_sha256": file_hash(state) if state.is_file() else None,
        "training_identity": ident.get("training_identity"),
        "identity_hash": manifest["identity_hash"],
        "closed_run_seeds": manifest["seeds"],
        "max_seconds": ident["max_seconds"], "render": ident["render"],
        "purpose": ident["purpose"], "elapsed_seconds": json.loads(
            (run / "elapsed.json").read_text(encoding="utf-8-sig"))["seconds"],
        "episodes": len(manifest["jobs"]),
    })

for row in rows:
    print(f"{row['policy']:22s} step={row['train_step']:6d} present={row['checkpoint_present']}"
          f" state={row['state_pt_present']} sha={ (row['checkpoint_sha256'] or '')[:16] }"
          f" elapsed={row['elapsed_seconds']:.2f}s episodes={row['episodes']}"
          f" seeds={row['closed_run_seeds']}")
print()
print("training_identity values:", sorted({row["training_identity"] for row in rows}))
print("identity hashes:", [(row["policy"], row["identity_hash"][:12]) for row in rows])
total = sum(row["elapsed_seconds"] for row in rows)
per_episode = total / sum(row["episodes"] for row in rows)
print(f"measured evaluation cost: total={total:.2f}s for {sum(r['episodes'] for r in rows)} episodes"
      f" -> {per_episode:.2f}s/episode; a 16x5=80 episode replication ~= "
      f"{80 * per_episode:.0f}s of rollout at these step counts")
out = {"reviewed_from": "closed D1 home evaluation manifests", "policies": rows,
       "measured_total_seconds": round(total, 2),
       "measured_seconds_per_episode": round(per_episode, 3)}
(LAB / "reports/d1_stage06_release_retreat_20260929/FROZEN_OBJECTS.json").write_text(
    json.dumps(out, indent=1) + "\n", encoding="utf-8")
print("wrote FROZEN_OBJECTS.json")
