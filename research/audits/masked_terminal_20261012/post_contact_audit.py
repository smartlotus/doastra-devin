from pathlib import Path
import numpy as np
from research.skill_recovery import common
from research import lane_provenance

ROOT = common.ROOT
RUN = ROOT / "runs/masked_terminal_20261012_r3"
MODELS = ("control_6101", "candidate_6101", "control_6102", "candidate_6102")


def audit():
    rows = []
    for model in MODELS:
        row, arrays = common.episode_unit(RUN / "evaluation", "evaluation", model)
        if not lane_provenance.reconcile(arrays)["matches"]:
            raise ValueError(f"raw action provenance failed: {model}")
        d = np.asarray(arrays["dxy"])
        yaw = np.asarray(arrays["yaw_error_deg"])
        contact = np.asarray(arrays["ee_block_contact"])
        n = min(len(d), len(yaw))
        contact_steps = np.flatnonzero(contact)
        simultaneous = np.flatnonzero((d[:n] <= 0.015) & (yaw[:n] <= 5.0))
        dmin = int(np.argmin(d[:n])); ymin = int(np.argmin(yaw[:n]))
        rows.append({
            "model": model,
            "success": bool(row["success"]),
            "steps": int(row["steps"]),
            "contact_onset_step": int(contact_steps[0]) if len(contact_steps) else None,
            "contact_last_step": int(contact_steps[-1]) if len(contact_steps) else None,
            "contact_steps": int(len(contact_steps)),
            "distance_min_step": dmin,
            "distance_min_mm": float(d[dmin] * 1000),
            "yaw_at_distance_min_deg": float(yaw[dmin]),
            "yaw_min_step": ymin,
            "yaw_min_deg": float(yaw[ymin]),
            "distance_at_yaw_min_mm": float(d[ymin] * 1000),
            "simultaneous_completion_steps": simultaneous.tolist(),
            "post_contact_replans": np.asarray(arrays["captured_replan_steps"])[
                np.asarray(arrays["captured_replan_steps"]) >= (int(contact_steps[0]) if len(contact_steps) else 10**9)
            ].tolist(),
        })
    if not rows[1]["contact_onset_step"] == 675 or not rows[1]["contact_last_step"] == 803:
        raise ValueError("candidate 6101 contact interval changed")
    report = {
        "status": "PASS",
        "run": str(RUN),
        "models": rows,
        "interpretation": "candidate_6101 has a prolonged post-contact loop; its distance and yaw minima are temporally separated, while candidate_6102 and both controls have a simultaneous completion state.",
        "scope": "offline raw-trajectory diagnosis; no new teacher query, reset, model update, or GPU run",
    }
    out = ROOT / "reports/masked_terminal_20261011"
    common.write_json(out / "N20_POST_CONTACT_AUDIT.json", report)
    lines = ["# N20 post-contact audit", "", "| Model | Contact interval | Distance minimum (mm; step) | Yaw minimum (deg; step) | Simultaneous completion |", "|---|---|---:|---:|---|"]
    for r in rows:
        interval = f"{r['contact_onset_step']}–{r['contact_last_step']} ({r['contact_steps']})" if r["contact_onset_step"] is not None else "none"
        simult = ", ".join(map(str, r["simultaneous_completion_steps"])) or "none"
        lines.append(f"| {r['model']} | {interval} | {r['distance_min_mm']:.2f}; {r['distance_min_step']} | {r['yaw_min_deg']:.3f}; {r['yaw_min_step']} | {simult} |")
    lines += ["", "Candidate 6101 begins contact at step 675 and remains in contact through step 803. Its closest position (5.51 mm) occurs at step 683 with 13.07 degrees yaw error; its lowest yaw error (0.019 degrees) occurs at step 722 with 38.21 mm distance. It never satisfies both completion thresholds at one state. The controls and candidate 6102 each have a simultaneous completion state at the end of their short contact interval.", "", "This supports a post-contact action-loop divergence as the immediate observable failure mode. It does not identify whether the cause is the learned representation, chunk continuation, or the terminal target because the existing run does not contain a counterfactual intervention.", ""]
    (out / "N20_POST_CONTACT_AUDIT.md").write_text("\n".join(lines), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(audit()["status"])
