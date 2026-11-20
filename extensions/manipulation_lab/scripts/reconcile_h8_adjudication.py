"""Offline reconciliation for the H8 restart arm (20260926 adjudication plan P0).

Read-only: rebuilds the candidate ledger from raw artifacts (checkpoints,
reports, receipts, teacher diagnostics, decision logs), recomputes the frozen
751-1000 plateau windows from raw per-update losses, verifies checkpoint
receipt hashes, and emits CANDIDATE_LEDGER.json plus ADJUDICATION.json. No
training, no model inference, no STOP/lock changes, no test-partition re-runs.
"""
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from manipulation_lab import adjudication as adj  # noqa: E402
from manipulation_lab.storage import file_hash  # noqa: E402

LAB = ROOT
H8 = LAB / "reports/m1_transport_20260925/experiment_007"
CANDIDATES = [879201, 879211, 879221, 879231, 879241, 879251]
DATASET = LAB / "datasets/m1_research_20260925_001"


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_decision_events():
    events = []
    for name in ("DECISION_LOG_aborted_envfix.json", "DECISION_LOG.json"):
        path = H8 / name
        if path.exists():
            for entry in json.loads(path.read_text()):
                events.append({"source_log": name, **entry})
    return events


def candidate_attempts(seed, events):
    rows = []
    for event in events:
        if int(event.get("seed", -1)) != seed:
            continue
        rows.append({"event": event.get("event"),
                     "source_log": event.get("source_log"),
                     "window_mean_loss": event.get("window_mean_loss"),
                     "verdict": event.get("verdict"),
                     "occurrences": 1})
    return rows


def checkpoint_state(run_dir, step):
    import torch
    path = Path(run_dir) / "checkpoints" / f"step_{step:06d}" / "state.pt"
    if not path.exists():
        return None
    return torch.load(path, map_location="cpu", weights_only=False)


def build_candidate(seed, events):
    run_dir = LAB / f"runs/training/m1_rst_seed{seed}_20260925_001"
    record = {"seed": seed, "run": str(run_dir), "attempts": candidate_attempts(seed, events),
              "config": f"configs/m1_rst_seed{seed}_train_20260925_001.json",
              "dataset": str(DATASET), "dataset_sha256": None,
              "infra_abort": False, "technical_exit": False, "paused_at": None,
              "screened_to_1000": (run_dir / "checkpoints/step_001000").exists(),
              "delivered": False, "window_mean_raw": None, "window_recompute": "unknown",
              "status": None, "steps": None, "active_seconds": None,
              "validation_dx_amplitude": None, "validation_dx_mae": None,
              "test_dx_amplitude": None, "test_dx_mae": None,
              "teacher_diag": None, "teacher_diag_ok": False,
              "checkpoint_step_1000_sha256": None, "checkpoint_step_10000_sha256": None,
              "lifted_count": 0, "home_successes": 0, "home_attempts": 0}

    dataset_bundle = DATASET / "bundle.json"
    if dataset_bundle.exists():
        record["dataset_sha256"] = file_hash(dataset_bundle)

    report_path = run_dir / "TRAINING_REPORT.json"
    if report_path.exists():
        report = json.loads(report_path.read_text())
        record["status"] = report.get("status")
        record["steps"] = report.get("steps")
        record["active_seconds"] = report.get("active_total_seconds")
        if record["status"] == "BUDGET_OVERRUN":
            record["infra_abort"] = True

    if record["status"] == "PAUSED" and (record["steps"] or 0) >= 1000:
        record["paused_at"] = record["steps"]

    ck1000 = run_dir / "checkpoints/step_001000"
    if ck1000.exists():
        receipt = json.loads((ck1000 / "checkpoint.json").read_text())
        actual = sha256_of(ck1000 / "state.pt")
        record["checkpoint_step_1000_sha256"] = actual
        record["checkpoint_step_1000_receipt_match"] = actual == receipt.get("sha256")
        import torch
        state = torch.load(ck1000 / "state.pt", map_location="cpu", weights_only=False)
        rows = [row for row in state["losses"] if adj.WINDOW_START <= row["step"] <= adj.WINDOW_END]
        try:
            record["window_mean_raw"] = adj.plateau_window_mean(rows)
            record["window_recompute"] = "recomputed_250_steps"
        except ValueError as exc:
            record["window_recompute"] = f"unknown: {exc}"

    if record["status"] == "COMPLETE":
        record["delivered"] = True
        ck10000 = run_dir / "checkpoints/step_010000"
        if ck10000.exists():
            receipt = json.loads((ck10000 / "checkpoint.json").read_text())
            actual = sha256_of(ck10000 / "state.pt")
            record["checkpoint_step_10000_sha256"] = actual
            record["checkpoint_step_10000_receipt_match"] = actual == receipt.get("sha256")
        diag_dir = H8 / f"TEACHER_DIAG_seed{seed}.json"
        diag_path = diag_dir / "TEACHER_DIAGNOSTICS.json"
        if diag_path.exists():
            diag = json.loads(diag_path.read_text())
            record["teacher_diag"] = str(diag_dir)
            record["teacher_diag_ok"] = True
            for partition, amp_key, mae_key in (("validation", "validation_dx_amplitude", "validation_dx_mae"),
                                                ("test", "test_dx_amplitude", "test_dx_mae")):
                clipped = diag.get("baselines_and_offset0", {}).get(partition, {}).get("policy_clipped", [])
                dx = next((row for row in clipped if row.get("axis") == "dx"), None)
                if dx is not None:
                    record[amp_key] = dx.get("moving_amplitude_ratio")
                    record[mae_key] = dx.get("mae")
        home = LAB / f"runs/evaluation/m1_rst_seed{seed}_home_20260925_001/episodes"
        if home.exists():
            for episode in sorted(home.iterdir()):
                receipt_episode = json.loads((episode / "episode.json").read_text())
                record["home_attempts"] += 1
                record["home_successes"] += int(receipt_episode.get("success", False))
                record["lifted_count"] += int(bool(receipt_episode.get("lifted", False)))
    record["screening_status"] = adj.candidate_screening_status(record)
    record["window_mean"] = record["window_mean_raw"]
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=str(LAB / "reports/h8_adjudication_20260926/adj_001"))
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    events = load_decision_events()
    candidates = [build_candidate(seed, events) for seed in CANDIDATES]

    ledger = {
        "schema_version": "h8-candidate-ledger-v1",
        "purpose": "P0 identity and endpoint adjudication for the H8 restart arm",
        "status": "complete",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "head_at_plan_time": "cf9fd84cb3995ac8566236146577b1d53b2d0d54",
        "inputs": {"decision_logs": [str(H8 / name) for name in
                                     ("DECISION_LOG_aborted_envfix.json", "DECISION_LOG.json")
                                     if (H8 / name).exists()],
                   "preregistration": str(H8 / "PREREGISTRATION.md"),
                   "historical_result": str(H8 / "RESULT.md")},
        "candidates": candidates,
    }
    ledger_path = out_dir / "CANDIDATE_LEDGER.json"
    ledger_path.write_text(json.dumps(ledger, indent=2))

    verdict = adj.adjudicate({"candidates": candidates})
    adjudication = {
        "schema_version": "h8-adjudication-v1",
        "purpose": "Preregistered-endpoint adjudication, raw-artifact recomputation",
        "status": "complete",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "ledger": str(ledger_path),
        "verdict": verdict,
        "notes": [
            "primary endpoint = exactly 3 delivered models, ALL passing the VALIDATION dx gate",
            "test-partition passes are conditional/supplementary, not the primary endpoint",
            "plateau rule out-of-sample discrimination is unobservable for discarded seeds "
            "(final outcomes unobserved); only continued-seed outcomes are measured",
            "879201 infrastructure abort is recorded explicitly, never reclassified as plateau",
        ],
    }
    (out_dir / "ADJUDICATION.json").write_text(json.dumps(adjudication, indent=2))
    print(json.dumps(verdict, indent=2))


if __name__ == "__main__":
    main()
