"""Fixed 120-control archived teacher prefix, followed by unchanged FTE6101.

Assemble as ab_b.long_block_worker alongside the unchanged fixed_block_worker.
This module does not import a teacher model or change the original worker globals.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from . import fixed_block_worker as base


SCHEMA = "ab-b-long-block-correction-frozen-v1"
MODE = "long_block_correction"
PREFIX_CONTROLS = 120
LIMITS = dict(base.LIMITS, fte_queries=424)
InvalidEvidence = base.InvalidEvidence
require = base.require


def validate_spec(spec, shard, deadline):
    require(spec["schema"] == SCHEMA and spec["mode"] == MODE
            and type(spec["teacher_prefix_controls"]) is int
            and spec["teacher_prefix_controls"] == PREFIX_CONTROLS,
            "a new fixed 120-control long-block contract is required")
    limits = spec["shards"][0]["limits"]
    require(all(limits.get(key, 0) == value for key, value in LIMITS.items())
            and limits.get("captures", 0) == 0, "long-block budget differs")
    # Reuse the unchanged original identity checks on a local translated value.
    # Neither spec nor the old module is mutated.
    translated = dict(spec, schema=base.SCHEMA, mode="fixed_block_correction",
                      shards=[dict(spec["shards"][0], limits=dict(base.LIMITS))]
                      if len(spec["shards"]) == 1 else spec["shards"])
    base.validate_spec(translated, shard, deadline)


def extended_prefix(members, root, archived):
    """Extract exactly twenty complete query + six-control groups, before motion."""
    events = [json.loads(line) for line in members[f"{root['root_id']}_DIAGNOSTIC_TRACE.jsonl"].splitlines()]
    cut = root["cut_after_executed_control"]
    branches = [i for i, event in enumerate(events)
                if event["kind"] == "branch" and event["arm"] == "ddim25"]
    require(len(branches) == 1, "archived teacher branch is not unique")
    groups = []
    for block in range(PREFIX_CONTROLS // 6):
        offset = branches[0] + 1 + block * 7
        group = events[offset:offset + 7]
        step = cut + block * 6
        expected_observation = (archived["anchor"] if not groups else groups[-1][-1])["observation_sha256"]
        require(len(group) == 7 and [row["kind"] for row in group] == ["query"] + ["control"] * 6
                and [row["step"] for row in group] == list(range(step, step + 7))
                and group[0]["eligible_lanes"] == 6
                and group[0]["observation_sha256"] == expected_observation
                and all(not row["success"] and not row["truncated"] for row in group[1:]),
                "archived 120-control teacher prefix is incomplete, discontinuous or terminal")
        groups.append(group)
    require(groups[0] == archived["teacher_prefix"], "first teacher block changed")
    return groups


def original_inputs(spec, members):
    archives = base.original_inputs(spec, members)
    for root, archived in zip(spec["roots"], archives, strict=True):
        archived["teacher_prefix_blocks"] = extended_prefix(members, root, archived)
    return archives


def recovery_inputs(spec):
    members = base.archive_members(Path("/kaggle/input"), spec["recovery_source"]["archive"])
    return original_inputs(spec, members)


def teacher_prefix(env, mj, ledger, root, window, groups, trace):
    require(len(groups) == 20, "exactly twenty teacher H6 blocks are required")
    cut = root["cut_after_executed_control"]
    for index, group in enumerate(groups):
        ledger.guard()
        block_cut = cut + index * 6
        require(env.current_step == block_cut and group[0]["step"] == block_cut
                and [event["step"] for event in group[1:]] == list(range(block_cut + 1, block_cut + 7))
                and [event["kind"] for event in group] == ["query"] + ["control"] * 6
                and group[0]["eligible_lanes"] == 6
                and all(not event["success"] and not event["truncated"] for event in group[1:]),
                "stored teacher block boundary differs")
        # The helper checks the actual adjacent camera/joint history, raw and
        # served float32 hashes, all six action bytes and each live native state.
        window = base.teacher_prefix(env, mj, ledger,
                                     dict(root, cut_after_executed_control=block_cut), window, group, trace)
    require(env.current_step == cut + PREFIX_CONTROLS, "long-prefix handback clock differs")
    return window


def root_row(root):
    return base.root_row(root) | dict(prefix_control_count=PREFIX_CONTROLS,
                                     handback_control=None, handback=None)


def correction(env, mj, pose_match, ledger, student, root, archived, row):
    name = root["root_id"]
    path = ledger.output / f"{name}_CORRECTION_TRACE.jsonl"
    row.update(counts_before=ledger.counts.copy())
    phase = "reset"
    try:
        ledger.guard()
        with path.open("x", encoding="utf-8") as trace:
            row["trace_path"] = path.name
            ledger.reserve(f"{name} reset", resets=1)
            frame, _ = env.reset(seed=root["reset_seed"])
            _, observation = base.prepare_history(frame, frame, previous_step=0, current_step=0)
            ok, dxy, yaw = pose_match(env.model, env.data, "T_sign_anchor", "T_block_anchor",
                                      pos_tol=.015, yaw_tol_deg=5.)
            reset = dict(kind="reset", step=0, physical_root_sha256=base.physical_reset_sha(env),
                         observation_sha256=observation,
                         integration_sha256=base.array_sha(base.integration(env, mj)),
                         dxy_m=float(dxy), yaw_deg=float(yaw), initially_successful=bool(ok))
            row["physical_root_sha256"] = reset["physical_root_sha256"]
            base.trace_line(base.PhaseTrace(trace, phase), reset)
            ledger.finish()
            base.compare_reference(reset, archived["reset"], tuple(reset))

            cut = root["cut_after_executed_control"]
            phase = "fte_qualification"
            row["fte_qualification_status"] = "STARTED"
            query, *controls = archived["fte_prefix"]
            qualify = base.PhaseTrace(trace, phase)
            window = base.restore_cut(env, mj, ledger, root, archived, qualify)
            reference = dict(queries={str(cut): query},
                             controls={control["step"] - 1: control for control in controls})
            _, pending, status = base.diagnostic_advance(
                env, mj, ledger, student, None, "fte6", window, cut + 6, qualify, reference)
            require(status == "CUT_REACHED" and env.current_step == cut + 6 and not len(pending),
                    "original FTE first six controls did not reach the archived boundary")
            base.compare_reference(qualify.last_query, query, base.QUERY_FIELDS)
            row["fte_qualification_status"] = "PASS"

            phase = "teacher_prefix"
            row["teacher_prefix_status"] = "STARTED"
            intervention = base.PhaseTrace(trace, phase)
            window = base.restore_cut(env, mj, ledger, root, archived, intervention)
            window = teacher_prefix(env, mj, ledger, root, window, archived["teacher_prefix_blocks"], intervention)
            row["teacher_prefix_status"] = "PASS"
            handback = intervention.last_control.copy()
            require(handback["step"] == cut + PREFIX_CONTROLS, "missing actual handback state")
            row.update(handback_control=env.current_step, handback=handback)
            base.trace_line(base.PhaseTrace(trace, "handback"),
                            dict(kind="handback", step=env.current_step,
                                 history_steps=[env.current_step - 1, env.current_step], pending_lanes=0,
                                 dxy_m=handback["dxy_m"], yaw_deg=handback["yaw_deg"],
                                 observation_sha256=handback["observation_sha256"],
                                 integration_sha256=handback["integration_sha256"]))

            # diagnostic_advance creates its own empty pending queue. No stored
            # FTE actions are reused on the teacher-visited history.
            phase = "fte_suffix"
            suffix = base.PhaseTrace(trace, phase)
            _, _, status = base.diagnostic_advance(env, mj, ledger, student, None, "fte6", window, 1000, suffix)
            require(status in base.KNOWN and (status != "TIMEOUT" or env.current_step == 1000),
                    "fixed-FTE suffix did not reach an original terminal")
            terminal = dict(step=env.current_step, status=status,
                            last_control=suffix.last_control or intervention.last_control, refusal=suffix.refusal)
            base.trace_line(base.PhaseTrace(trace, "terminal"), dict(kind="terminal", **terminal))
            base.os.fsync(trace.fileno())
            row.update(status=status, terminal=terminal)
    except Exception as error:
        attempted = ledger.counts != row["counts_before"] or ledger.pending is not None
        category = "INVALID" if isinstance(error, (InvalidEvidence, base.ReplayMismatch)) else "TECHNICAL_UNKNOWN"
        if attempted:
            row["status"] = category
        row["failure"] = base.failure_details(error, phase)
        for key in ("fte_qualification_status", "teacher_prefix_status"):
            if row[key] == "STARTED":
                row[key] = category
    if row["trace_path"] is not None:
        try:
            row.update(trace_sha256=base.digest(path), trace_bytes=path.stat().st_size)
        except OSError as error:
            row["status"] = "TECHNICAL_UNKNOWN"
            row["failure"] = row["failure"] or base.failure_details(error, "trace_digest")
    row.update(counts_after=ledger.counts.copy(), pending=ledger.pending)
    base.commit(ledger.output / f"{name}_CORRECTION.json", row)


def run(spec, shard_id, output, env_source, scene, teacher_root, heads_root, absolute_deadline):
    validate_spec(spec, shard_id, absolute_deadline)
    ledger = base.ScreenLedger(output, shard_id, spec, absolute_deadline)
    rows = [root_row(root) for root in spec["roots"]]
    env, failure, phase = None, None, "archive"
    try:
        ledger.guard()
        archives = recovery_inputs(spec)
        for row, archived in zip(rows, archives, strict=True):
            original = archived["result"]
            row.update(cut_sha256=original["cut_sha256"], cut_input_sha256=original["cut_input_sha256"],
                       cut_integration_sha256=archived["anchor"]["integration_sha256"],
                       cut_native_sha256=json.loads(archived["packet"]["metadata"].item())["native_sha256"],
                       archived_fte_status="TIMEOUT", archived_teacher_status=original["teacher_status"],
                       archived_teacher_last_control=original["teacher_last_control"])
        phase = "runtime"
        ledger.guard()
        env, mj, pose_match, student = base.runtime(spec, env_source, scene, teacher_root, heads_root)
        require(env.model.opt.timestep == .002 and env.max_steps == 1000, "SO100 timestep or horizon differs")
        phase = "correction"
        for root, archived, row in zip(spec["roots"], archives, rows, strict=True):
            correction(env, mj, pose_match, ledger, student, root, archived, row)
            if row["failure"] is not None:
                failure = row["failure"] | {"root_id": row["root_id"]}
                break
    except Exception as error:
        failure = base.failure_details(error, phase)
    finally:
        if env is not None:
            try:
                env.close()
            except Exception as error:
                failure = failure or base.failure_details(error, "runtime_close")
    status = ("COMPLETE" if failure is None and ledger.pending is None
              and all(row["status"] in base.KNOWN for row in rows) else "INCOMPLETE")
    result = dict(contract_id=spec["contract_id"], shard=shard_id, status=status,
                  teacher_prefix_controls=PREFIX_CONTROLS, correction_rows=rows,
                  episodes=[], samples=[], counts=ledger.counts, pending=ledger.pending,
                  failure=failure, automatic_replay=False, observed_utc=datetime.now(timezone.utc).isoformat())
    base.commit(output / "SHARD_RESULT.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    parser.add_argument("shard", type=int, choices=(1,))
    parser.add_argument("output", type=Path)
    parser.add_argument("env_source", type=Path)
    parser.add_argument("scene", type=Path)
    parser.add_argument("teacher", type=Path)
    parser.add_argument("heads", type=Path)
    parser.add_argument("deadline_monotonic", type=float)
    args = parser.parse_args()
    spec = base.read(args.spec)
    validate_spec(spec, args.shard, args.deadline_monotonic)
    args.output.mkdir(exist_ok=False)
    result = run(spec, args.shard, args.output, args.env_source, args.scene, args.teacher, args.heads,
                 args.deadline_monotonic)
    print(json.dumps({k: v for k, v in result.items() if k not in {"episodes", "samples"}}, indent=2))
