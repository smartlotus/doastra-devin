from pathlib import Path
import numpy as np
from research.skill_recovery import common, teacher_feature_bridge as bridge
from research.late_supervision.data import query_window
from research.perception_lifecycle.probe import bound_release
from research.p1_closeout.runtime import Budget, progress


def execute(cfg, run, *, server_factory=None):
    run = Path(run)
    budget = Budget(run, cfg["caps_hours"]["features"])
    budget.tick()
    source = Path(cfg["full_features"])
    full = common.read_json(source / "RESULT.json")
    with np.load(source / "FEATURES.npz", allow_pickle=False) as f:
        z, labels, seeds = f["z"], f["labels"], f["reset_seeds"]
    if len(z) != 12 or set(seeds.tolist()) != {20287007}:
        raise ValueError("repair requires the same twelve complete full windows")
    q = cfg["terminal"]
    saved = common.episode_unit(run, "terminal_feature", "672")
    server = None
    try:
        if saved:
            row, arrays = saved
            if row["query_sha256"] != q["sha256"]:
                raise ValueError("terminal feature input drift")
            vector, target = arrays["z"], arrays["label"]
        else:
            if common.sha256_file(q["path"]) != q["sha256"]:
                raise ValueError("terminal query input SHA drift")
            server = (server_factory or bridge.TeacherConditioningServer)(bridge.load_protocol(), device="cuda")
            server.load()
            stats = bridge.ActionStats(common.read_json(cfg["action_stats"]))
            with np.load(q["path"], allow_pickle=False) as raw:
                vector = np.asarray(server.conditioning(query_window(raw)), dtype=np.float32)
                target = stats.normalize(raw["label"]).astype(np.float32)
            if vector.shape != (cfg["feature_dim"],) or not np.isfinite(vector).all():
                raise ValueError("terminal conditioning output invalid")
            common.episode_unit(run, "terminal_feature", "672",
                                row={"query_sha256": q["sha256"], "valid_lanes": q["valid_lanes"]},
                                arrays={"z": vector, "label": target})
        if target.shape != (6, 2) or q["valid_lanes"] != 5:
            raise ValueError("terminal target must contain six lanes with five valid lanes")
        masks = np.ones((13, 6, 2), dtype=np.float32)
        masks[-1, q["valid_lanes"]:, :] = 0.0
        common.atomic_npz(run / "FEATURES.npz",
                          z=np.concatenate([z, vector[None]], axis=0),
                          labels=np.concatenate([labels, target[None]], axis=0),
                          reset_seeds=np.concatenate([seeds, np.asarray([20287007], dtype=np.int64)]),
                          masks=masks)
        result = {"status": "COMPLETE", "contract_digest": cfg["digest"],
                  "samples": 13, "full_windows": 12, "terminal_valid_lanes": 5,
                  "invalid_terminal_lanes": 1,
                  "feature_sha256": common.sha256_file(run / "FEATURES.npz"),
                  "teacher_action_queries": 0}
        common.write_json(run / "RESULT.json", result)
        progress(run, "N20 repair terminal features", samples_done=13, samples_planned=13)
        budget.tick()
        return result
    finally:
        if server is not None and server._server.backend is not None:
            bound_release(server._server.backend)
            server._server.backend = None
