"""Audit registered root dossiers and paired feasibility estimates."""
from collections import Counter
from hashlib import sha256
from itertools import combinations, product
import json
import math
from pathlib import Path
import struct

from pilot_paired import paired
from pilot_policies import ARMS, intervention_step


SEEDS = (954111001, 954111002)
PLAN = tuple(product(SEEDS, ARMS))
VALID = ("SUCCESS", "TIMEOUT")
REFUSED = ("REFUSED_NONFINITE_SIBLING", "REFUSED_OUTSIDE_ENVELOPE_OR_NONFINITE")


def proposed_sha(block):
    assert len(block) == 6 and all(len(row) == 2 for row in block)
    assert all(math.isfinite(x) for row in block for x in row)
    return sha256(b"".join(struct.pack("<ff", *row) for row in block)).hexdigest()


def in_bounds(action, bounds):
    return all(lo <= x <= hi for lo, x, hi in zip(bounds[0], action, bounds[1], strict=True))


def verify_block(event, selected, arm, bounds):
    original = event["original_m"]
    sibling = event["sibling_m"]
    proposal = event["proposed_m"]
    proposed_sha(original)
    if sibling is None:
        assert proposal is None and event["exposure"] == REFUSED[0]
        assert selected == original
    else:
        def f32(value):
            try:
                return struct.unpack("<f", struct.pack("<f", value))[0]
            except OverflowError:
                return None
        proposed = sibling if arm in ("fixed_sibling", "random_sibling") else [
            [f32(2.0*a-b) if b is not None else None for a, b in zip(pair, other, strict=True)]
            for pair, other in zip(original, sibling, strict=True)]
        assert proposal == proposed
        legal = all(all(x is not None for x in lane) and in_bounds(lane, bounds) for lane in proposal)
        assert event["exposure"] == ("DELIVERED" if legal else REFUSED[1])
        assert selected == (proposal if legal else original)
    distances = [math.dist(a, b) for a, b in zip(selected, original, strict=True)]
    assert all(abs(x-y) <= 1e-15 for x, y in zip(distances, event["delivered_displacement_m"], strict=True))


def verify_trace(body, row, root, bounds):
    assert dict(bytes=len(body), sha256=sha256(body).hexdigest()) == row["trace"]
    records = [json.loads(line) for line in body.splitlines()]
    expected_boundary = intervention_step(row["arm"], root["reset_seed"])
    assert row["assigned_step"] == expected_boundary
    assert records[-1] == dict(kind="terminal", step=row["controls"], status=row["status"])
    step = queries = 0
    last_query = -1
    block = event = failure = None
    success = clipped = refused = reset = False
    exposure = "NO_INTERVENTION" if expected_boundary is None else "NOT_REACHED"
    for entry in records[:-1]:
        kind = entry["kind"]
        assert not (success or clipped or refused) or kind == "technical"
        if kind == "reset":
            assert not reset and entry is records[0] and entry["step"] == 0
            assert entry["physical_root_sha256"] == root["native_vector_sha256"]
            assert entry["canonical_root_sha256"] == root["physical_reset_sha256"]
            assert entry["observation_sha256"] == row["initial_observation_sha256"]
            observed = entry["observation_sha256"]
            reset = True
            success = entry["initially_successful"]
            assert success == (entry["dxy_m"] <= .015 and abs(entry["yaw_deg"]) <= 5.)
        elif kind == "intervention":
            assert reset and entry["step"] == step == expected_boundary and step % 6 == 0
            assert exposure == "NOT_REACHED" and event is None
            event = entry
            exposure = event["exposure"]
            queries += 1
        elif kind == "query":
            assert reset and step % 6 == 0 and entry["step"] == step
            assert last_query < step
            last_query = step
            assert entry["observation_sha256"] == observed
            block = entry["selected_m"]
            assert proposed_sha(block) == entry["selected_sha256"]
            assert (step == expected_boundary) == (event is not None)
            if event is not None:
                verify_block(event, block, row["arm"], bounds)
                event = None
            queries += 1
        elif kind in ("control", "envelope_refusal"):
            assert block is not None and last_query == step-step%6
            assert entry["step"] == step+1 and entry["action"] == block[step%6]
            legal = in_bounds(entry["action"], bounds)
            assert legal == (kind == "control")
            if legal:
                step += 1
                assert step <= 1000 and math.isfinite(entry["dxy_m"]) and math.isfinite(entry["yaw_deg"])
                success = entry["success"]
                clipped = entry["truncated"]
                assert success == (entry["dxy_m"] <= .015 and abs(entry["yaw_deg"]) <= 5.)
                assert clipped == (step == 1000)
                observed = entry["observation_sha256"]
                for name in ("observation_sha256", "integration_sha256"):
                    assert len(bytes.fromhex(entry[name])) == 32
            else:
                refused = True
        elif kind == "technical":
            assert failure is None and entry is records[-2]
            assert entry["type"] == row["technical_error"] and entry["pending"] == row["pending"]
            failure = entry
        else:
            raise AssertionError("Unexpected episode record kind")
    if failure is None:
        assert event is None and reset and row["technical_error"] is row["pending"] is None
        outcome = "SUCCESS" if success else "TIMEOUT" if clipped else "ACTION_OUT_OF_ENVELOPE" if refused else None
        assert row["status"] == outcome and step == row["controls"]
        expected = dict(resets=1, controls=step, physics_steps=50*step, fte_queries=queries, native_policy_queries=queries,
                        teacher_queries=0, teacher_nfe=0, optimizer_updates=0)
        assert row["charges"] == expected
    else:
        assert row["status"] == "TECHNICAL_UNKNOWN" and step <= row["controls"] <= step+1
        assert row["charges"]["controls"] <= step+1 and row["charges"]["fte_queries"] <= queries+2
    assert row["exposure"] == exposure
    return records


def root_dossier(result, raw_traces, expected, contract_id, limits, bounds):
    assert result["contract_id"] == contract_id and result["root"] == expected
    assert result["automatic_replay"] is False
    roster = [dict(seed=seed, arm=arm, assigned_step=intervention_step(arm, expected["reset_seed"])) for seed, arm in PLAN]
    assert result["registered_cells"] == roster
    rows = result["rows"]
    assert [(row["seed"], row["arm"]) for row in rows] == list(PLAN[:len(rows)])
    actual_missing = [(cell["seed"], cell["arm"]) for cell in result["missing"]]
    assert actual_missing == list(PLAN[len(rows):])
    counts = Counter({key: 0 for key in limits})
    starts = set()
    originals = {}
    for row in rows:
        assert row["root"] == expected["id"]
        assert set(row["charges"]) == set(limits)
        assert all(type(value) is int and value >= 0 for value in row["charges"].values())
        body = raw_traces[f"{row['root']}_{row['seed']}_{row['arm']}_TRACE.jsonl"]
        records = verify_trace(body, row, expected, bounds)
        if row["arm"] == "original":
            originals[row["seed"]] = records
        else:
            reference = originals[row["seed"]]
            end = next((i for i, entry in enumerate(records)
                        if entry["kind"] in ("intervention", "technical")), len(records))
            assert records[:end] == reference[:end]
        if row["status"] in VALID:
            starts.add(row["initial_observation_sha256"])
        counts.update(row["charges"])
    assert len(starts) <= 1
    assert counts == result["counts"] and all(counts[k] <= limit for k, limit in limits.items())
    complete = len(rows) == 8 and all(row["status"] in VALID for row in rows)
    if complete:
        assert result["status"] == "COMPLETE" and result["pending"] is result["error_type"] is None
    else:
        assert result["status"] == "INCOMPLETE"
    return rows


def summarize(verified_rows, root_ids):
    assert len(root_ids) == len(set(root_ids)) == 8
    table = {(row["root"], row["seed"], row["arm"]): row for row in verified_rows}
    assert len(table) == len(verified_rows) and table.keys() <= set(product(root_ids, SEEDS, ARMS))
    studies = {}
    for seed in SEEDS:
        outcomes = {}
        added = {}
        for arm in ARMS:
            outcomes[arm] = []
            added[arm] = []
            for root in root_ids:
                row = table.get((root, seed, arm))
                status = row["status"] if row else None
                outcomes[arm].append(status == "SUCCESS" if status in VALID else None)
                called = bool(row and row["exposure"] in ("DELIVERED", *REFUSED))
                added[arm].append(called)
        contrasts = {}
        for first, second in combinations(ARMS, 2):
            stats = paired(list(zip(outcomes[first], outcomes[second], strict=True)))
            stats["second_triggered"] = sum(added[second])
            stats["second_triggered_baseline_successes"] = sum(
                status is True and called for status, called in zip(outcomes["original"], added[second], strict=True))
            stats["second_triggered_baseline_failures"] = sum(
                status is False and called for status, called in zip(outcomes["original"], added[second], strict=True))
            contrasts[f"{first}:{second}"] = stats
        studies[seed] = dict(contrasts=contrasts, planned_roots=len(root_ids))
    rows = [dict(root=root, seed=seed, arm=arm,
                 outcome=table[(root, seed, arm)] if (root, seed, arm) in table else None)
            for root, seed, arm in product(root_ids, SEEDS, ARMS)]
    return dict(planned_episodes=64, verified_rows=len(table), roots=root_ids, per_seed=studies,
                cells=rows, eligibility="FEASIBILITY_ONLY")
