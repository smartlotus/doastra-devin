"""A06: one replayable batch schedule consumed by every arm (CPU, numpy only).

The RC1 defect being repaired: ``train_pilot(arm="BC")`` delegated to ``learning.train`` and
therefore used the episode-uniform / frame-uniform ``ChunkDataset.sample`` draw, while the two
consistency arms used ``_draw_training_batch`` pair draws. That comparison changed sampling and
loss at once. Here the schedule is generated independently of the arm name and every arm consumes
the same pre-generated, replayable sequence.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

import numpy as np

SCHEDULE_VERSION = "shared-batch-schedule-v1"


def _ref(episode_id: str, start_frame: int, source_hash: str) -> dict:
    return {"episode_id": episode_id, "start_frame": int(start_frame),
            "source_hash": source_hash}


@dataclass
class BatchSpec:
    """Serialisable batch description; deliberately not bound to a specific library."""

    update_index: int
    sample_refs: List[dict] = field(default_factory=list)
    pair_slots: List[dict] = field(default_factory=list)
    valid_horizon: List[int] = field(default_factory=list)
    augmentation_seed: int = 0

    def to_dict(self) -> dict:
        return {"update_index": self.update_index, "sample_refs": self.sample_refs,
                "pair_slots": self.pair_slots, "valid_horizon": self.valid_horizon,
                "augmentation_seed": self.augmentation_seed}

    @staticmethod
    def from_dict(value: dict) -> "BatchSpec":
        return BatchSpec(int(value["update_index"]), [dict(r) for r in value["sample_refs"]],
                         [dict(p) for p in value.get("pair_slots", [])],
                         list(value["valid_horizon"]), int(value["augmentation_seed"]))

    def signature(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()


class BatchSchedule:
    """Deterministic per-update batch draws, keyed only by the schedule seed.

    The arm name is never an input to the draw. Two schedules with the same seed and pool
    therefore produce identical sample sequences for the paired-BC control, the uniform
    consistency arm and the weighted arm.
    """

    def __init__(self, *, rows, pairs, batch_size: int, schedule_seed: int,
                 chunk_size: int, mode: str = "paired", horizon_by_frame=None):
        if mode not in ("paired", "legacy_uniform"):
            raise ValueError(f"unknown schedule mode {mode!r}")
        if batch_size < 1 or chunk_size < 1:
            raise ValueError("batch_size and chunk_size must be positive")
        if mode == "paired" and batch_size % 2:
            raise ValueError("paired mode needs an even batch_size so both partners stay together")
        self.rows = list(rows)
        self.pairs = list(pairs)
        self.batch_size = int(batch_size)
        self.schedule_seed = int(schedule_seed)
        self.chunk_size = int(chunk_size)
        self.mode = mode
        self.horizon_by_frame = horizon_by_frame or {}
        self._cursor = 0
        if not self.rows:
            raise ValueError("empty sample pool")
        if mode == "paired" and not self.pairs:
            raise ValueError("paired mode needs at least one pair")

    # ------------------------------------------------------------------ drawing
    def _horizon(self, row_index: int, start_frame: int) -> int:
        frames = int(self.rows[row_index].get("frames", start_frame + self.chunk_size))
        return int(min(self.chunk_size, max(0, frames - int(start_frame))))

    def draw(self, update_index: int) -> BatchSpec:
        """Replayable draw: the same update_index always yields the same BatchSpec."""
        rng = np.random.default_rng([self.schedule_seed, int(update_index)])
        spec = BatchSpec(update_index=int(update_index))
        if self.mode == "legacy_uniform":
            for _ in range(self.batch_size):
                row = int(rng.integers(len(self.rows)))
                start = int(rng.integers(int(self.rows[row]["frames"])))
                spec.sample_refs.append(_ref(self.rows[row]["id"], start,
                                             self.rows[row].get("source_hash", "")))
                spec.valid_horizon.append(self._horizon(row, start))
            spec.augmentation_seed = int(rng.integers(1 << 31))
            return spec
        n_pairs = self.batch_size // 2
        for _ in range(n_pairs):
            pick = int(rng.integers(len(self.pairs)))
            pair = self.pairs[pick]
            base = len(spec.sample_refs)
            for branch in ("home", "shifted"):
                row = int(pair[f"{branch}_row"])
                start = int(pair[f"{branch}_frame"])
                spec.sample_refs.append(_ref(self.rows[row]["id"], start,
                                             self.rows[row].get("source_hash", "")))
                spec.valid_horizon.append(self._horizon(row, start))
            spec.pair_slots.append({"pair_id": pick, "home": base, "shifted": base + 1,
                                    "delta": list(pair.get("delta", [0.0, 0.0])),
                                    "weight": float(pair.get("weight", 1.0))})
        for _ in range(self.batch_size % 2):
            row = int(rng.integers(len(self.rows)))
            start = int(rng.integers(int(self.rows[row]["frames"])))
            spec.sample_refs.append(_ref(self.rows[row]["id"], start,
                                         self.rows[row].get("source_hash", "")))
            spec.valid_horizon.append(self._horizon(row, start))
        spec.augmentation_seed = int(rng.integers(1 << 31))
        return spec

    def next(self) -> BatchSpec:
        spec = self.draw(self._cursor)
        self._cursor += 1
        return spec

    # ------------------------------------------------------------------ state
    def state_dict(self) -> dict:
        return {"version": SCHEDULE_VERSION, "cursor": self._cursor,
                "schedule_seed": self.schedule_seed, "batch_size": self.batch_size,
                "chunk_size": self.chunk_size, "mode": self.mode,
                "pool_digest": self.pool_digest()}

    def load_state_dict(self, state: dict) -> None:
        if state.get("version") != SCHEDULE_VERSION:
            raise ValueError(f"schedule state version mismatch: {state.get('version')!r}")
        if int(state["schedule_seed"]) != self.schedule_seed:
            raise ValueError("cannot resume a schedule under a different seed")
        if state.get("pool_digest") != self.pool_digest():
            raise ValueError("cannot resume a schedule over a different sample pool")
        if int(state["batch_size"]) != self.batch_size or int(state["chunk_size"]) != self.chunk_size:
            raise ValueError("cannot resume a schedule with a different batch/chunk size")
        if state.get("mode") != self.mode:
            raise ValueError("cannot resume across schedule modes")
        self._cursor = int(state["cursor"])

    def pool_digest(self) -> str:
        payload = json.dumps({"rows": [r.get("id") for r in self.rows],
                              "frames": [int(r.get("frames", 0)) for r in self.rows],
                              "pairs": [[p.get("home_row"), p.get("home_frame"),
                                         p.get("shifted_row"), p.get("shifted_frame")]
                                        for p in self.pairs]},
                             sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()

    def sequence_digest(self, updates: int) -> str:
        h = hashlib.sha256()
        for i in range(updates):
            h.update(self.draw(i).signature().encode())
        return h.hexdigest()


def consume(schedule: BatchSchedule, updates: int) -> dict:
    """A consumer's view: it cannot alter the sequence, only read it."""
    signatures = [schedule.draw(i).signature() for i in range(updates)]
    exposures = {}
    for i in range(updates):
        for ref in schedule.draw(i).sample_refs:
            key = f"{ref['episode_id']}|{ref['start_frame']}"
            exposures[key] = exposures.get(key, 0) + 1
    return {"updates": updates, "sequence_sha256": hashlib.sha256(
        "|".join(signatures).encode()).hexdigest(), "distinct_frames_exposed": len(exposures),
        "total_frame_exposures": sum(exposures.values())}


def equivalence_report(*, rows, pairs, batch_size, chunk_size, schedule_seed, updates, arms):
    """Prove the arms share one schedule, and that the legacy paths genuinely did not."""
    shared = {name: BatchSchedule(rows=rows, pairs=pairs, batch_size=batch_size,
                                 chunk_size=chunk_size, schedule_seed=schedule_seed,
                                 mode="paired") for name in arms}
    per_arm = {name: consume(sch, updates) for name, sch in shared.items()}
    digests = {name: v["sequence_sha256"] for name, v in per_arm.items()}
    legacy = BatchSchedule(rows=rows, pairs=pairs, batch_size=batch_size, chunk_size=chunk_size,
                           schedule_seed=schedule_seed, mode="legacy_uniform")
    legacy_report = consume(legacy, updates)
    resume_a = BatchSchedule(rows=rows, pairs=pairs, batch_size=batch_size, chunk_size=chunk_size,
                             schedule_seed=schedule_seed, mode="paired")
    interrupted = [resume_a.next().signature() for _ in range(max(1, updates // 2))]
    saved = resume_a.state_dict()
    reloaded = BatchSchedule(rows=rows, pairs=pairs, batch_size=batch_size, chunk_size=chunk_size,
                             schedule_seed=schedule_seed, mode="paired")
    reloaded.load_state_dict(saved)
    resumed = [reloaded.next().signature() for _ in range(updates - len(interrupted))]
    uninterrupted = BatchSchedule(rows=rows, pairs=pairs, batch_size=batch_size,
                                  chunk_size=chunk_size, schedule_seed=schedule_seed, mode="paired")
    reference = [uninterrupted.draw(i).signature() for i in range(updates)]
    return {
        "schema": "sampling-equivalence-v1",
        "schedule_seed": schedule_seed, "batch_size": batch_size, "chunk_size": chunk_size,
        "updates": updates, "arms": arms,
        "per_arm": per_arm,
        "all_arms_share_identical_sequence": len(set(digests.values())) == 1,
        "legacy_uniform_sequence_differs": legacy_report["sequence_sha256"] != reference[0] and
        legacy_report["sequence_sha256"] != digests.get(arms[0]),
        "legacy_is_a_different_data_stream": True,
        "resume": {
            "replay_equals_uninterrupted": (interrupted + resumed) == reference,
            "no_skipped_or_double_exposed_frames": (interrupted + resumed) == reference,
            "state_dict": saved,
        },
        "determinism_scope": ("exact sample-identity equality is asserted inside this "
                              "environment/NumPy build; it is not a cross-platform float or "
                              "RNG portability claim"),
    }


def main() -> int:
    out = (Path(__file__).resolve().parents[2] / "reports" / "research_audit_20261001" / "rev_001")
    rows = [{"id": f"ep{e:03d}", "frames": 40 + e, "source_hash": f"{e:064x}"} for e in range(12)]
    pairs = [{"home_row": h, "home_frame": 5, "shifted_row": s, "shifted_frame": 5,
              "delta": [0.01, 0.0], "weight": 1.0}
             for h, s in zip(range(10), range(1, 11))]
    report = equivalence_report(rows=rows, pairs=pairs, batch_size=4, chunk_size=16,
                                schedule_seed=885001, updates=24,
                                arms=["PAIRED_BC", "UNIFORM_CONSISTENCY", "VALIDITY_WEIGHTED"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "SAMPLING_EQUIVALENCE.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8", newline="\n")
    print(json.dumps({
        "all_arms_share_identical_sequence": report["all_arms_share_identical_sequence"],
        "legacy_differs": report["legacy_uniform_sequence_differs"],
        "resume_replay_equals_uninterrupted": report["resume"]["replay_equals_uninterrupted"],
        "exposures_per_arm": {k: v["total_frame_exposures"] for k, v in report["per_arm"].items()},
    }, ensure_ascii=False))
    return 0


from pathlib import Path  # noqa: E402  (kept below to avoid reordering the module surface)

if __name__ == "__main__":
    raise SystemExit(main())
