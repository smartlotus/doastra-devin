"""CPU tests for the RC1 pilot (dataset assembly, pair alignment, consistency wiring, driver).

No GPU, no network, no real model weights: the fixture queue is a short synthetic trace set in
the lab schema, and the only training is a 2-update CPU smoke run plus a 3-update pause/resume
drill of one consistency arm through the real lab loop (random initialisation), pinning that
home and shifted partners share one batch, that a batch costs exactly one model forward, and
that the checkpoint/pause/resume receipts behave like the lab's own training.
"""
from __future__ import annotations

import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "src"))

from manipulation_lab import rc1_pilot
from manipulation_lab.dataset import ChunkDataset, verify_dataset
from manipulation_lab.learning import TrainSpec
from manipulation_lab.specs import TaskSpec
from manipulation_lab.storage import atomic_write, digest, file_hash, identity, write_json

STEPS = 12
FRAMES = STEPS + 1
SIZE = 128
CONTROL_HZ = 10
GOAL = np.array([0.24, 0.065])
#: Designed block-to-target distances (m): progress hits every registered quantile (0.1..0.9)
#: inside the 0.05 window, and the last five frames place the block within tolerance so the
#: synthetic SuccessTracker reaches success/lifted like a real expert episode.
DXY = 0.065 * np.array([1., 1., .9, .8, .7, .6, .5, .4, .265, .18, .1, 0., 0.])
BASES = (900001, 900002, 900003, 900004, 900005, 900006)
SHIFTED = ((900001, 0, 1), (900001, 1, -1), (900002, 0, 1),
           (900002, 1, -1), (900003, 0, 1), (900003, 1, -1))
DELTA = 0.010
#: Constant EE-position jitter of the shifted episodes: a nonzero recorded defect per pair.
DEFECT = np.array([0.0008, -0.0004])
RUNTIME = LAB / ".runtime" / "rc1_pytest"
SO101_PY = Path(r"C:\Users\28389\Desktop\lerobot\so101-workspace\envs\so101\python.exe")


def _packed(arrays):
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    return buffer.getvalue()


def _episode_arrays(episode_index, seed, *, axis=None, sign=None):
    """One short synthetic trace in the lab schema (12 steps, 13 frames)."""
    rng = np.random.default_rng(seed)
    delta = np.zeros(2)
    if axis is not None:
        delta[axis] = sign * DELTA
    object_xy = GOAL[None, :] + np.stack([DXY, np.zeros(FRAMES)], axis=1) + delta
    object_xyz = np.concatenate([object_xy, np.full((FRAMES, 1), 0.012)], axis=1)
    object_xyz[4:7, 2] = 0.05                       # lifted by a grasped, off-table carry
    goal_xyz = np.concatenate([np.broadcast_to(GOAL + delta, (FRAMES, 2)),
                               np.full((FRAMES, 1), 0.012)], axis=1)
    ee_xy = object_xy.copy()
    ee_xy[8:] = object_xy[8:] + np.array([0.06, 0.])   # retreated beyond retreat_distance
    defect = DEFECT * (1.0 + 0.37 * (episode_index % 3))   # nonzero recorded defect per pair
    ee_xyz = np.concatenate([ee_xy + delta + defect, np.full((FRAMES, 1), 0.05)], axis=1)
    action = np.array([[.30, .10, -.20, -1.], [.30, .10, -.20, -1.], [.10, .05, -.10, .6],
                       [0., 0., 0., 1.], [0., 0., 0., 1.], [0., 0., 0., 1.], [0., 0., 0., 1.],
                       [.20, 0., 0., 1.], [.20, 0., 0., 1.], [0., 0., 0., 1.],
                       [0., 0., 0., -1.], [0., 0., 0., -1.]])
    action[:, 0] += 0.00002 * (2 ** episode_index)     # per-episode scale (train-only stats pin)
    state = np.broadcast_to(np.array([0., -1.7, 1.7, 1.3, 0., 0.8]), (FRAMES, 6)).copy()
    state[:, 5] += 0.0005 * (2 ** episode_index)       # jaw channel: invisible to the site FK
    state += rng.normal(0., 0.002, (FRAMES, 6))
    contact = np.zeros(FRAMES, dtype=bool)
    contact[4:7] = True
    ready = np.zeros(FRAMES, dtype=bool)
    ready[8:] = True
    quat = np.array([1., 0., 0., 0.])
    return {
        "action": action,
        "phase": np.array(["approach"] * 4 + ["lower"] * 4 + ["release"] * 4),
        "time": np.arange(FRAMES) / CONTROL_HZ,
        "observation.state": state.astype(np.float32),
        "object_pose": np.concatenate([object_xyz, np.broadcast_to(quat, (FRAMES, 4))], axis=1),
        "goal_pose": np.concatenate([goal_xyz, np.broadcast_to(quat, (FRAMES, 4))], axis=1),
        "ee_pose": np.concatenate([ee_xyz, np.broadcast_to(quat, (FRAMES, 4))], axis=1),
        "linear_speed": np.where(ready, 0., 0.05),
        "angular_speed": np.where(ready, 0., 0.4),
        "fixed_contact": contact, "moving_contact": contact,
        "table_contact": ~contact, "jaw_open": ready,
        "observation.images.cam_top": rng.integers(0, 256, (FRAMES, SIZE, SIZE, 3), dtype=np.uint8),
        "observation.images.cam_side": rng.integers(0, 256, (FRAMES, SIZE, SIZE, 3), dtype=np.uint8),
    }


def _write_queue(root):
    """A synthetic RC1 queue (schema rc1-joint-pair-v1): 6 home + 6 shifted attempts."""
    run = root / "queue"
    (run / "episodes").mkdir(parents=True)
    current = identity(TaskSpec(), True)
    current["purpose"] = "development_only"
    current["rc1_collection"] = {"schema": "rc1-joint-pair-v1", "delta_m": DELTA, "axes": [0, 1],
                                 "queue": "T", "home_seeds": list(BASES)}
    attempts = [{"index": index, "seed": seed, "condition": "home"}
                for index, seed in enumerate(BASES)]
    number = 900101
    for base, axis, sign in SHIFTED:
        attempts.append({"index": len(attempts), "seed": number, "condition": "shifted",
                         "base_seed": base, "axis": axis, "sign": sign, "delta": sign * DELTA})
        number += 1
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as out:
        for relative in current["files"]:
            out.write(LAB / relative, relative)
    atomic_write(run / "source.zip", archive.getvalue())
    write_json(run / "manifest.json", {
        "identity": current, "identity_hash": digest(current), "attempts": attempts,
        "max_seconds": 600, "seeds": [a["seed"] for a in attempts],
        "source_archive_sha256": file_hash(run / "source.zip")})
    for attempt in attempts:
        arrays = _episode_arrays(attempt["index"], attempt["seed"],
                                 axis=attempt.get("axis"), sign=attempt.get("sign"))
        directory = run / "episodes" / f"{attempt['index']:03d}"
        directory.mkdir(parents=True)
        atomic_write(directory / "trace.npz", _packed(arrays))
        write_json(directory / "episode.json", {
            "index": attempt["index"], "seed": attempt["seed"], "identity": digest(current),
            "source": "simulation_expert", "steps": STEPS, "success": True, "lifted": True,
            "termination": "success", "error": None, "seconds": 1.2, "final_phase": "retreat",
            "trace_sha256": file_hash(directory / "trace.npz"), "condition": attempt["condition"],
            "base_seed": attempt.get("base_seed"), "axis": attempt.get("axis"),
            "sign": attempt.get("sign"), "delta": attempt.get("delta")})
    return run


@pytest.fixture(scope="module")
def queue_fixture():
    if RUNTIME.exists():
        shutil.rmtree(RUNTIME, ignore_errors=True)
    RUNTIME.mkdir(parents=True)
    queue = _write_queue(RUNTIME)
    dataset = RUNTIME / "dataset"
    rc1_pilot.build_queue_dataset(queue, dataset, hold_out=2)
    try:
        yield queue, dataset
    finally:
        shutil.rmtree(RUNTIME, ignore_errors=True)


def _load_driver():
    path = LAB / "scripts" / "run_rc1_pilot_20260930.py"
    spec = importlib.util.spec_from_file_location("rc1_pilot_driver", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _train_only_stats(out, bundle):
    train = {episode_id for episode_id in bundle["splits"]["train"]}
    states, actions = [], []
    for row in bundle["episodes"]:
        if row["id"] not in train:
            continue
        states.append(np.load(out / row["files"]["observation.state"]["path"])[:row["frames"]])
        actions.append(np.load(out / row["files"]["action"]["path"])[:row["frames"]])
    states = np.concatenate(states).astype(np.float64)
    actions = np.concatenate(actions).astype(np.float64)
    return {"observation.state": {"mean": states.mean(0).tolist(),
                                  "std": np.maximum(states.std(0), 1e-3).tolist()},
            "action": {"mean": actions.mean(0).tolist(),
                       "std": np.maximum(actions.std(0), 1e-3).tolist()}}


def _all_row_stats(out, bundle):
    states, actions = [], []
    for row in bundle["episodes"]:
        states.append(np.load(out / row["files"]["observation.state"]["path"])[:row["frames"]])
        actions.append(np.load(out / row["files"]["action"]["path"])[:row["frames"]])
    states = np.concatenate(states).astype(np.float64)
    actions = np.concatenate(actions).astype(np.float64)
    return {"observation.state": {"mean": states.mean(0).tolist()},
            "action": {"mean": actions.mean(0).tolist()}}


def test_build_queue_dataset_passes_verification_with_train_only_stats(queue_fixture):
    queue, out = queue_fixture
    with pytest.raises(FileExistsError):
        rc1_pilot.build_queue_dataset(queue, out, hold_out=2)
    bundle = verify_dataset(out)
    assert len(bundle["episodes"]) == 12 and bundle["schema"] == 1
    assert bundle["source"] == "simulation_expert"
    assert {k: len(v) for k, v in bundle["splits"].items()} == {"train": 10, "validation": 1, "test": 1}
    ids = sorted(row["id"] for row in bundle["episodes"])
    assert bundle["splits"]["validation"] == ids[:1]
    assert bundle["splits"]["test"] == ids[1:2]
    assert bundle["splits"]["train"] == ids[2:]
    assert bundle["stats_from"] == bundle["splits"]["train"]
    assert bundle["purpose"] == "development_only"
    assert len(bundle["attempts"]) == 12
    conditions = {900001 + i: "home" for i in range(6)}
    for base, axis, sign in SHIFTED:
        conditions[900101 + SHIFTED.index((base, axis, sign))] = "shifted"
    for row in bundle["episodes"]:
        expected = digest({"queue": "T", "seed": row["seed"],
                           "condition": conditions[row["seed"]]})[:20]
        assert row["id"] == expected
        with np.load(queue / "episodes" / f"{row['source_index']:03d}" / "trace.npz") as raw:
            assert row["initial_object"] == raw["object_pose"][0].tolist()
            assert row["initial_goal"] == raw["goal_pose"][0].tolist()
    # statistics reproduce from the train partition only, and differ from the all-row values
    expected = _train_only_stats(out, bundle)
    assert bundle["stats"] == expected
    whole = _all_row_stats(out, bundle)
    assert bundle["stats"]["observation.state"]["mean"] != whole["observation.state"]["mean"]
    assert bundle["stats"]["action"]["mean"] != whole["action"]["mean"]


def test_reconstruct_positions_equals_anchor_plus_cumsum():
    anchor = np.array([[0.20, 0.0], [0.24, 0.01]])
    increments = np.arange(2 * 3 * 2, dtype=np.float64).reshape(2, 3, 2) * 0.001
    positions = rc1_pilot.reconstruct_positions(anchor, increments)
    assert positions.shape == (2, 3, 2)
    assert np.allclose(positions, anchor[:, None, :] + np.cumsum(increments, axis=1), rtol=0, atol=0)
    # one anchor per chunk: a single-frame anchor broadcasts over the horizon
    assert np.allclose(rc1_pilot.reconstruct_positions(np.array([0.2, 0.0]), increments[0]),
                       np.array([0.2, 0.0]) + np.cumsum(increments[0], axis=0))
    # denormalisation of the first two channels with the dataset action statistics
    chunk = np.array([[[2.0, -1.0], [0.0, 0.5]]])
    mean, std = np.array([0.1, 0.2]), np.array([0.5, 2.0])
    assert np.allclose(rc1_pilot.physical_increments(chunk, mean, std),
                       np.array([[[1.1, -1.8], [0.1, 1.2]]]))
    tensor = torch.as_tensor(increments)
    assert np.allclose(rc1_pilot.reconstruct_positions(torch.as_tensor(anchor), tensor).numpy(),
                       anchor[:, None, :] + np.cumsum(increments, axis=1), rtol=0, atol=1e-6)


def test_pair_alignment_deterministic_and_faithful(queue_fixture):
    queue, out = queue_fixture
    first = rc1_pilot.pair_alignment(queue)
    second = rc1_pilot.pair_alignment(queue)
    assert digest(first) == digest(second)
    assert len(first) == len(SHIFTED)
    for record in first:
        base, axis, sign = next(item for item in SHIFTED if item[0] == record["home_seed"]
                                and item[1] == record["axis"] and item[2] == record["sign"])
        assert record["shifted_seed"] == 900101 + SHIFTED.index((base, axis, sign))
        assert record["delta"] == sign * DELTA
        vector = [DELTA, 0.] if axis == 0 else [0., DELTA]
        assert record["delta_vector"] == [sign * value for value in vector]
        assert len(record["pairs"]) == 9
        home_index = next(a["index"] for a in
                          json.loads((queue / "manifest.json").read_text())["attempts"]
                          if a["seed"] == record["home_seed"])
        with np.load(queue / "episodes" / f"{home_index:03d}" / "trace.npz") as home_raw, \
                np.load(queue / "episodes" / f"{record['shifted_episode']:03d}" / "trace.npz") as shifted_raw:
            for pair in record["pairs"]:
                assert 0 <= pair["home_frame"] < STEPS and 0 <= pair["shifted_frame"] < STEPS
                ee_home = home_raw["ee_pose"][pair["home_frame"], :2]
                ee_shifted = shifted_raw["ee_pose"][pair["shifted_frame"], :2]
                expected = (ee_shifted - ee_home - np.asarray(pair["delta"])).tolist()
                assert pair["defect"] == pytest.approx(expected, abs=1e-12)
                assert pair["ee_home"] == pytest.approx(ee_home.tolist(), abs=1e-12)
    # the training pair table never crosses the split boundary
    bundle = verify_dataset(out)
    pairs = rc1_pilot.training_pairs(queue, bundle)
    train = set(bundle["splits"]["train"])
    assert pairs
    assert all(pair["home_episode"] in train and pair["shifted_episode"] in train for pair in pairs)


def test_validity_weights_follow_the_registered_formula(queue_fixture):
    _queue, out = queue_fixture
    bundle = verify_dataset(out)
    pairs, tau, gate = rc1_pilot._weighted_pair_table(bundle["rc1"]["recorded_run"], bundle,
                                                      "VALIDITY_WEIGHTED", None)
    assert tau == rc1_pilot.TAU_FROZEN_M and gate["pass"] is True and gate["nominal"] == len(pairs)
    for pair in pairs:
        magnitude = float(np.linalg.norm(pair["defect"]))
        assert pair["weight"] == pytest.approx(np.exp(-magnitude ** 2 / tau ** 2)
                                               * pair["mask_alignment"], abs=1e-15)
    uniform, tau_uniform, gate_uniform = rc1_pilot._weighted_pair_table(
        bundle["rc1"]["recorded_run"], bundle, "UNIFORM_CONSISTENCY", None)
    assert tau_uniform is None
    assert all(pair["weight"] == 1.0 for pair in uniform)
    assert gate_uniform["ess"] == pytest.approx(float(len(uniform)))
    with pytest.raises(ValueError):
        rc1_pilot._weighted_pair_table(bundle["rc1"]["recorded_run"], bundle,
                                       "VALIDITY_WEIGHTED", 0.0)


def test_consistency_term_matches_the_hand_computed_value():
    """Pin the physical-metre convention: denorm x max_delta, cumsum, anchor, weighted mean."""
    chunk = torch.zeros(4, 16, 4)
    chunk[0, :, 0] = 1.0      # pair 0 home: +1.0 command units/step on x
    chunk[1, :, 0] = 0.5      # pair 0 shifted
    chunk[2, :, 0] = 0.0      # pair 1 home
    chunk[3, :, 0] = 2.0      # pair 1 shifted
    anchors = torch.tensor([[0.20, 0.0], [0.21, 0.0], [0.20, 0.0], [0.21, 0.0]])
    stats = {"mean": [0.1, 0.0, 0.0, 0.0], "std": [0.5, 1.0, 1.0, 1.0]}
    slots = [{"pair": 0, "home": 0, "shifted": 1}, {"pair": 1, "home": 2, "shifted": 3}]
    pairs = [{"delta": [0.01, 0.0], "weight": 1.0}, {"delta": [0.01, 0.0], "weight": 0.5}]
    term = rc1_pilot._consistency_term(policy_chunk=chunk, slots=slots, pairs=pairs,
                                       anchors=anchors, action_stats=stats, max_delta=0.008,
                                       lam=1.0, device="cpu")
    weighted = rc1_pilot._consistency_term(policy_chunk=chunk, slots=slots[:1], pairs=pairs[:1],
                                           anchors=anchors, action_stats=stats, max_delta=0.008,
                                           lam=3.0, device="cpu")
    vanished = rc1_pilot._consistency_term(policy_chunk=chunk, slots=slots[:1],
                                           pairs=[{"delta": [0.01, 0.0], "weight": 0.0}],
                                           anchors=anchors, action_stats=stats, max_delta=0.008,
                                           lam=1.0, device="cpu")
    # expected: anchor + cumsum(denorm(chunk) * max_delta), residual vs the recorded delta,
    # per-pair L1 over horizon and planar channels, then the registered weighted mean.
    increments = (chunk.numpy()[..., :2] * np.asarray(stats["std"])[:2]
                  + np.asarray(stats["mean"])[:2])
    positions = anchors.numpy()[:, None, :] + np.cumsum(increments, axis=1) * 0.008
    residuals = [float(np.abs(positions[slot["shifted"]] - positions[slot["home"]]
                              - np.asarray(pair["delta"])).sum())
                 for slot, pair in zip(slots, pairs)]
    weights = [pair["weight"] for pair in pairs]
    assert float(term) == pytest.approx(float(np.dot(weights, residuals)) / sum(weights), rel=1e-6)
    assert float(weighted) == pytest.approx(3.0 * residuals[0], rel=1e-6)
    assert float(vanished) == 0.0


def test_pair_sampler_shares_the_batch_and_costs_one_forward(queue_fixture):
    _queue, out = queue_fixture
    data = ChunkDataset(out, "train", 16)
    rng = np.random.default_rng(7)
    pairs = [{"home_row": 0, "home_frame": 3, "shifted_row": 1, "shifted_frame": 5}]
    indices, trace, slots = rc1_pilot._draw_training_batch(rng, pairs, data, 4)
    assert len(indices) == 4 and len(slots) == 2
    assert [row["branch"] for row in trace] == ["pair_home", "pair_shifted"] * 2
    for slot in slots:
        home, shifted = trace[slot["home"]], trace[slot["shifted"]]
        assert home["branch"] == "pair_home" and shifted["branch"] == "pair_shifted"
        assert home["pair_index"] == shifted["pair_index"] == slot["pair"]
    indices, trace, slots = rc1_pilot._draw_training_batch(rng, pairs, data, 3)
    assert len(indices) == 3 and len(slots) == 1
    assert trace[-1]["branch"] == "uniform" and trace[-1]["pair_index"] is None


def test_consistency_arm_training_smoke(queue_fixture, monkeypatch):
    queue, dataset = queue_fixture
    spec = TrainSpec(updates=2, batch_size=2, chunk_size=16, action_steps=4, dim_model=64,
                     encoder_layers=2, learning_rate=1e-4, max_seconds=300, checkpoint_every=1,
                     device="cpu", purpose="development_only", resource_scope="shared_project",
                     sampling_mode="uniform", seed=885001, sampler_seed=885002,
                     task_reference="goal_position_v1")
    run = LAB / ".runtime/training/rc1_pytest_smoke"
    forwards = {"n": 0}
    real_model = rc1_pilot.model

    def counting_model(local_spec, image_size):
        policy = real_model(local_spec, image_size)
        inner = policy.model.forward

        def counted(batch):
            forwards["n"] += 1
            return inner(batch)

        policy.model.forward = counted
        return policy

    monkeypatch.setattr(rc1_pilot, "model", counting_model)
    report = trace = state = None
    try:
        report = rc1_pilot.train_pilot(run, str(dataset), spec, arm="UNIFORM_CONSISTENCY",
                                       fk=rc1_pilot.EeSiteFK())
        trace = json.loads((run / "SAMPLING_TRACE.json").read_text(encoding="utf-8-sig"))
        state = torch.load(run / "checkpoints/step_000002/state.pt", map_location="cpu",
                           weights_only=False)
        assert (run / "checkpoints/step_000002").is_dir()
    finally:
        shutil.rmtree(run, ignore_errors=True)
    assert report["complete"] is True and report["steps"] == 2
    assert report["rc1"]["arm"] == "UNIFORM_CONSISTENCY"
    assert report["rc1"]["lam"] == 1.0 and report["rc1"]["tau_m"] is None
    assert report["rc1"]["ess"]["pass"] is True
    assert report["rc1"]["normalization"].startswith("physical metres")
    assert report["parameters_changed"] is True
    assert len(state["losses"]) == 2
    assert all(np.isfinite(row["consistency"]) for row in state["losses"])
    assert all(0.0 < row["consistency"] < 5.0 for row in state["losses"])
    assert all(np.isfinite(row["loss_bc"]) for row in state["losses"])
    # one forward per update, plus the initial, per-checkpoint and final validations:
    # the consistency term adds no extra model forward beyond the BC batch
    expected_forwards = spec.updates + 1 + spec.updates // spec.checkpoint_every + 1
    assert forwards["n"] == expected_forwards
    # every update's batch carried paired home/shifted partners in the same batch
    assert [row["branch"] for row in trace["updates"][0]["samples"]] == ["pair_home", "pair_shifted"]
    assert [row["branch"] for row in trace["updates"][1]["samples"]] == ["pair_home", "pair_shifted"]
    assert trace["sampling_contract"]["pair_count"] >= 1


def test_consistency_arm_pause_and_resume(queue_fixture):
    """Pause/resume/elapsed behave like learning.train: a paused run resumes its own attempt."""
    _queue, dataset = queue_fixture
    spec = TrainSpec(updates=3, batch_size=2, chunk_size=16, action_steps=4, dim_model=64,
                     encoder_layers=2, learning_rate=1e-4, max_seconds=300, checkpoint_every=1,
                     device="cpu", purpose="development_only", resource_scope="shared_project",
                     sampling_mode="uniform", seed=885001, sampler_seed=885002,
                     task_reference="goal_position_v1")
    run = LAB / ".runtime/training/rc1_pytest_resume"
    shutil.rmtree(run, ignore_errors=True)
    first = second = state = None
    try:
        first = rc1_pilot.train_pilot(run, str(dataset), spec, arm="UNIFORM_CONSISTENCY",
                                      fk=rc1_pilot.EeSiteFK(), pause_after=1)
        assert first["complete"] is False and first["status"] == "PAUSED" and first["steps"] == 1
        assert (run / "checkpoints/step_000001").is_dir()
        assert not (run / "checkpoints/step_000002").exists()
        second = rc1_pilot.train_pilot(run, str(dataset), spec, arm="UNIFORM_CONSISTENCY",
                                       fk=rc1_pilot.EeSiteFK(), resume=True)
        state = torch.load(run / "checkpoints/step_000003/state.pt", map_location="cpu",
                           weights_only=False)
    finally:
        shutil.rmtree(run, ignore_errors=True)
    assert second["complete"] is True and second["steps"] == 3
    assert len(state["losses"]) == 3
    assert [row["step"] for row in state["losses"]] == [1, 2, 3]
    assert second["rc1"]["pair_table_sha256"] == first["rc1"]["pair_table_sha256"]
    assert second["active_total_seconds"] >= first["active_total_seconds"]


def test_train_pilot_rejects_unknown_or_uncalibrated_arms(queue_fixture):
    _queue, dataset = queue_fixture
    spec = TrainSpec(updates=1, device="cpu", purpose="development_only")
    with pytest.raises(ValueError):
        rc1_pilot.train_pilot(LAB / ".runtime/training/unused", str(dataset), spec, arm="NOPE")
    with pytest.raises(ValueError):
        rc1_pilot.train_pilot(LAB / ".runtime/training/unused", str(dataset), spec,
                              arm="VALIDITY_WEIGHTED")
    with pytest.raises(ValueError):
        rc1_pilot.train_pilot(LAB / ".runtime/training/unused", str(dataset), spec,
                              arm="UNIFORM_CONSISTENCY", lam=-1.0)


def test_driver_unit_wiring():
    driver = _load_driver()
    assert driver.PY == SO101_PY
    assert len(driver.UNITS) == 12
    expected_ids = [f"{arm}_seed{seed}_queue{queue}" for arm in driver.ARMS
                    for seed in driver.SEEDS for queue in driver.QUEUES]
    assert [unit["id"] for unit in driver.UNITS] == expected_ids
    for unit in driver.UNITS:
        slug = unit["arm"].lower()
        assert unit["dataset"] == f"datasets/rc1_queue_{unit['queue'].lower()}_20260930"
        assert unit["seed"] in driver.SEEDS and unit["arm"] in driver.ARMS
        assert unit["train_run"] == (f"runs/training/rc1_pilot_{slug}_seed{unit['seed']}"
                                     f"_q{unit['queue'].lower()}_20260930_001")
        assert unit["eval_run"] == (f"runs/evaluation/rc1_pilot_{slug}_seed{unit['seed']}"
                                    f"_q{unit['queue'].lower()}_home_20260930_001")
        assert unit["updates"] == 5000
    windows = [unit["reset_seeds"] for unit in driver.UNITS]
    flat = [seed for window in windows for seed in window]
    assert len(flat) == 12 * 25
    assert len(set(flat)) == len(flat)                      # disjoint
    assert flat == list(range(driver.RESET_BASE, driver.RESET_BASE + 12 * 25))   # contiguous
    for unit in driver.UNITS:
        seeds = unit["reset_seeds"]
        assert seeds == list(range(seeds[0], seeds[0] + driver.RESETS_PER_MODEL))
    recipe = driver.TRAIN_SPEC
    assert recipe["updates"] == 5000 and recipe["max_seconds"] == 1200
    assert (recipe["batch_size"], recipe["chunk_size"], recipe["action_steps"]) == (4, 16, 4)
    assert (recipe["dim_model"], recipe["encoder_layers"]) == (128, 2)
    assert recipe["learning_rate"] == 0.0001 and recipe["checkpoint_every"] == 250
    assert recipe["purpose"] == "research" and recipe["sampling_mode"] == "uniform"
    assert recipe["task_reference"] == "goal_position_v1"
    assert (driver.CALIB_LAMBDAS, driver.CALIB_SEED, driver.CALIB_QUEUE, driver.CALIB_UPDATES) \
        == ((0.3, 1.0, 3.0), 885001, "A", 1500)
    module, args = driver.train_cli_args("BC", "runs/training/x_20260930_001", "configs/c.json",
                                         "datasets/d", resume=False, lam=None)
    assert module == "manipulation_lab" and args[:2] == ["train", "--run"] and "--execute" in args
    module, args = driver.train_cli_args("BC", "runs/training/x_20260930_001", None, "datasets/d",
                                         resume=True, lam=None)
    assert module == "manipulation_lab" and args[:2] == ["train-resume", "--run"]
    module, args = driver.train_cli_args("UNIFORM_CONSISTENCY", "runs/training/x_20260930_001",
                                         "configs/c.json", "datasets/d", resume=False, lam=None)
    assert module == "manipulation_lab.rc1_pilot"
    assert args[args.index("--arm") + 1] == "UNIFORM_CONSISTENCY" and "--lam" not in args
    module, args = driver.train_cli_args("VALIDITY_WEIGHTED", "runs/training/x_20260930_001",
                                         "configs/c.json", "datasets/d", resume=False, lam=1.0)
    assert args[args.index("--arm") + 1] == "VALIDITY_WEIGHTED"
    assert float(args[args.index("--lam") + 1]) == 1.0


def test_driver_calibration_refuses_when_frozen(monkeypatch, tmp_path):
    driver = _load_driver()
    frozen = tmp_path / "lambda_calibration.json"
    frozen.write_text(json.dumps({"selected_lam": 1.0}), encoding="utf8")
    monkeypatch.setattr(driver, "LAMBDA_FILE", frozen)
    with pytest.raises(SystemExit):
        driver.calibrate()


def test_driver_single_flight_lock(monkeypatch, tmp_path):
    driver = _load_driver()
    lock = tmp_path / "rc1_pilot.pid"
    monkeypatch.setattr(driver, "PID_LOCK", lock)
    import psutil
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)",
                                driver.DRIVER_SCRIPT])
    try:
        lock.write_text(json.dumps({"pid": sleeper.pid, "script": driver.DRIVER_SCRIPT,
                                    "created": psutil.Process(sleeper.pid).create_time()}),
                        encoding="utf8")
        with pytest.raises(SystemExit):
            driver.acquire_pilot_lock()
    finally:
        sleeper.kill()
        sleeper.wait()
    token = driver.acquire_pilot_lock()
    assert json.loads(lock.read_text(encoding="utf-8-sig"))["pid"] == os.getpid()
    driver.release_pilot_lock(token)
    assert not lock.exists()
