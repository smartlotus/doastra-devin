from pathlib import Path
import numpy as np
from research.skill_recovery import common, rollout
from research.baseline_stability.compute import SeededServer
from research.perception_lifecycle.probe import bound_release, camera_stats
from research.fte_followup.recovery_validation import ResetGuard, physical_initial_state
from research import lane_provenance
from research.p1_closeout.runtime import Budget, progress
from . import config


class CheckedServer:
    def __init__(self, inner, health): self.inner, self.health, self.receipts = inner, health, []
    def chunk(self, window):
        receipt = [{c: camera_stats(frame[c], self.health) for c in ("cam_top", "cam_side")} for frame in window]
        if not all(item["healthy"] for frame in receipt for item in frame.values()): raise ValueError("unhealthy N21 camera")
        self.receipts.append(receipt)
        private = [dict(frame, cam_top=np.asarray(frame["cam_top"]).copy(), cam_side=np.asarray(frame["cam_side"]).copy()) for frame in window]
        return self.inner.chunk(private)
    def synchronize(self): self.inner.synchronize()


def evaluate(cfg, run):
    from spatial.backend import RealBackend
    run = Path(run); budget = Budget(run, cfg["cap_hours"]); budget.tick(); backend = RealBackend("cuda"); rows = []
    source = common.episode_unit(cfg["source"]["source_run"], "relabel", cfg["source"]["source_key"])[1]
    try:
        for model in cfg["models"]:
            saved = common.episode_unit(run, "evaluation", model)
            if saved:
                row, arrays = saved
                if not lane_provenance.reconcile(arrays)["matches"]: raise ValueError("saved N21 provenance drift")
            else:
                inner = SeededServer(cfg, cfg["endpoints"][model]["run"], "cuda")
                try:
                    server = CheckedServer(inner, cfg["camera_health"]); late = {}
                    def callback(event):
                        budget.tick(); step = event["step"]; progress(run, "N21 five-lane execution diagnostic", model=model, episode_step=step)
                        if step <= cfg["prefix_steps"]:
                            for field in ("dxy", "yaw_error_deg", "block_xy", "target_xy", "ee_xy", "joint_state"):
                                if not np.allclose(event["truth"][field], source[field][step], atol=1e-8, rtol=0): raise ValueError("N21 prefix drift: " + field)
                        if step == cfg["prefix_steps"]:
                            state_sha, physical = physical_initial_state(backend)
                            hashes = [{c: camera_stats(frame[c], cfg["camera_health"])["sha256"] for c in ("cam_top", "cam_side")} for frame in event["window"]]
                            if state_sha != cfg["late_state_sha256"] or hashes != cfg["late_camera_sha256"]: raise ValueError("N21 late state/camera mismatch")
                            late.update(state_sha=state_sha, hashes=hashes, physical=physical)
                    callback, capture = lane_provenance.instrument(callback)
                    row, arrays = rollout.trajectory(ResetGuard(backend, cfg["initial_state_sha256"]), server,
                        condition=common.condition_for_cell("home"), reset_seed=cfg["source"]["seed"], inference_seed=1000000+cfg["source"]["seed"],
                        mode="h6", horizon=cfg["horizon"], executed_length=cfg["execution_length"], max_steps=cfg["max_steps"], record_images=False, on_replan=callback)
                    if not late or not row["valid"]: raise ValueError("N21 late state not reached")
                    arrays, proof = lane_provenance.finalize(capture, arrays)
                    row.update(model=model, execution_length=cfg["execution_length"], valid=True, late_state_sha256=late["state_sha"],
                               late_camera_sha256=late["hashes"], camera_health_all_valid=True, provenance=proof, camera_receipts=server.receipts)
                    common.episode_unit(run, "evaluation", model, row=row, arrays=arrays)
                finally:
                    teacher_backend = inner.teacher._server.backend
                    if teacher_backend is not None:
                        bound_release(teacher_backend)
                        inner.teacher._server.backend = None
            rows.append(row); budget.tick(); progress(run, "N21 five-lane execution diagnostic", episodes_done=len(rows), episodes_planned=4)
        result = {"status":"COMPLETE", "contract_digest":cfg["digest"], "rows":rows, "reading":config.decide(cfg, rows), "episodes":len(rows), "teacher_action_queries":0, "new_reset_states":0, "execution_length":5, "scope":cfg["scope"]}
        common.write_json(run / "RESULT.json", result); return result
    finally:
        bound_release(backend)
