"""Read-only, conservative closeout of the original fixed 24 native cells.

This report never substitutes for NATIVE_AUDIT or successor admission. Only
full-byte accepted publication members can establish committed outcomes.
"""
import argparse
from collections import Counter
import ast
import gzip
import json
from pathlib import Path

import analyze_native as core
import analyze_native_formal as formal

require, read, audit = core.require, core.read, core.audit
COMMITTED = {"SUCCESS", "TIMEOUT", "ACTION_OUT_OF_ENVELOPE", "INELIGIBLE_INITIAL"}


def _counts(counts, limits):
    require(set(counts) == set(limits) == core.COUNT_KEYS
            and all(type(v) is int and 0 <= v <= limits[k] for k, v in counts.items())
            and counts["physics_steps"] == 50 * counts["controls"]
            and counts["teacher_queries"] == counts["teacher_nfe"] == counts["optimizer_updates"] == 0,
            "partial reserved counts or frozen scientific cap differs")


def partial_data(spec, stage, compact, members, manifest, prefix):
    """Validate genuinely archived partial producer data, never require COMPLETE.

    The caller must first run accepted_archive with the frozen notebook checker.
    This function does not accept a user-authored terminal-readback receipt.
    """
    require(compact["contract_id"] == spec["contract_id"] and compact["shard"] == stage["id"]
            and compact["status"] in {"COMPLETE", "INCOMPLETE", "PAUSED", "TECHNICAL_UNKNOWN", "NATIVE_CALIBRATION_INCOMPLETE"}
            and compact.get("mode", "formal") == "formal"
            and compact["elapsed_seconds"] >= 0, "partial terminal identity differs")
    ledger = json.loads(members["LEDGER.json"]) if "LEDGER.json" in members else None
    if ledger is not None:
        require(ledger["contract_id"] == spec["contract_id"], "partial ledger contract differs")
        _counts(ledger["counts"], stage["limits"])
    pin = compact.get("matrix_detail")
    if pin is None:
        require(compact["status"] != "COMPLETE", "complete result cannot omit its matrix")
        return dict(rows=[], attempted_roots=[r["id"] for r in spec["evaluation_roots"]], physical_roots={},
                    counts=ledger["counts"] if ledger else None, compact_counts=compact.get("counts"),
                    pending=ledger.get("pending") if ledger else compact.get("pending"),
                    uncommitted_streams=[n for n in members if "TRACE.jsonl" in n or "PHYSICS.jsonl" in n],
                    elapsed_seconds=compact["elapsed_seconds"], producer_status=compact["status"], prefix=prefix,
                    evidence_gap="Accepted incomplete outer result has no committed matrix. All submitted cells remain unknown.",
                    active_cap_exceeded=compact["elapsed_seconds"] > stage["active_seconds"])
    require(pin["path"] == "SHARD_RESULT.json" and audit.pinned(members[pin["path"]], pin),
            "partial committed detail pin differs")
    if ledger is None:
        return dict(rows=[],attempted_roots=[r["id"] for r in spec["evaluation_roots"]],physical_roots={},
                    counts=None,compact_counts=compact.get("counts"),pending=compact.get("pending"),
                    uncommitted_streams=[n for n in members if "TRACE.jsonl" in n or "PHYSICS.jsonl" in n],
                    elapsed_seconds=compact["elapsed_seconds"],producer_status=compact["status"],prefix=prefix,
                    evidence_gap="Matrix exists but authoritative reservation ledger is missing. No committed outcome is admitted; all submitted cells/costs remain uncertain.",
                    active_cap_exceeded=compact["elapsed_seconds"] > stage["active_seconds"])
    detail = json.loads(members[pin["path"]])
    for key in ("contract_id", "shard", "mode", "models", "fits", "parities", "physical_roots"):
        require(detail[key] == compact[key], "partial compact/detail differs: " + key)
    # The pinned outer wrapper may replace status/failure and advance counts
    # from a newer ledger after killing an interrupted worker. Preserve both.
    if compact.get("outer_failure") is None:
        require(detail["status"] == compact["status"] and detail["failure"] == compact["failure"],
                "worker/outer result differs without a recorded outer failure")
    require(detail["sentinels"] == detail["prefixes"] == [], "partial opened extra scientific work")
    eid, = stage["endpoint_ids"]
    model = next(m for s in manifest["sources"] for m in s["models"] if m["id"] == eid)
    require(len(detail["models"]) <= 1 and len(detail["fits"]) <= 1 and len(detail["parities"]) <= 1,
            "partial endpoint roster differs")
    for loaded in detail["models"]:
        require(loaded["endpoint_id"] == eid and loaded["binding"] == model["expected_binding"]
                and loaded["checkpoint_schema"] == model["checkpoint_schema"]
                and loaded["frozen_fingerprint"] == model["frozen_fingerprint"]
                and loaded["optimizer_updates"] == 0, "partial loaded endpoint differs")
        body = members[loaded["checkpoint"]["path"]]
        require(audit.pinned(body, loaded["checkpoint"]) and audit.pinned(body, model["checkpoint"]),
                "partial retained checkpoint bytes differ")
    for fit in detail["fits"]:
        require(fit["endpoint_id"] == eid and core.readout.no_elapsed(fit["fit"]) == core.readout.no_elapsed(model["final_fit"]),
                "partial fixed historical fit differs")
    for parity in detail["parities"]:
        require(parity["endpoint_id"] == eid and parity["batch_size"] == 1
                and parity["source"] == "historical_frames" and audit.is_hash(parity["cached_action_sha256"])
                and parity["cached_action_sha256"] == parity["serving_action_sha256"]
                and parity["max_abs_action_difference_m"] == 0., "partial batch1 serving parity differs")
    rows = detail["evaluations"]
    require(len(rows) == compact["evaluations_count"] <= 6
            and len({r["evaluation_root_id"] for r in rows}) == len(rows)
            and all(r["endpoint_id"] == eid for r in rows), "partial committed cell inventory differs")
    require(not rows or len(detail["models"]) == len(detail["fits"]) == len(detail["parities"]) == 1,
            "partial evaluations lack fixed endpoint qualification")
    core.verify_physical_roots(detail["physical_roots"], spec["evaluation_roots"], spec["forbidden_reset_sha256"], rows)
    expected = prefix["expected_paired_roots"]
    require(all(expected.get(k, v) == v for k, v in detail["physical_roots"].items()), "partial actual physical pairing differs")
    committed, attempts = [], Counter()
    mapping = json.loads(members["PHYSICS_MODEL_MAP.json"]) if rows else None
    for row in rows:
        if row["status"] in COMMITTED:
            observed = core.episode_trace(members, row, spec["action_bounds_m"], 1000)
        else:
            require(row["status"] == "TECHNICAL_UNKNOWN", "unknown committed-row disposition differs")
            core.checked_gzip(members,row,"compressed_trace","trace_file","trace_bytes","trace_sha256")
            try:
                observed = core.episode_trace(members, row, spec["action_bounds_m"], 1000)
            except (ValueError,KeyError) as error:
                observed = dict(status="TECHNICAL_UNKNOWN",controls=row["controls"],queries=row["queries"],
                                physical_root_sha256=row["physical_root_sha256"],
                                incomplete_trace_error=dict(type=type(error).__name__,message=str(error)))
        physical = None
        if row["status"] in COMMITTED:
            physical, observations = core.physical_stream(members, row["observer"], mapping, row["controls"])
            trace = [json.loads(line) for line in gzip.decompress(members[row["trace_file"]]).splitlines()]
            states = [r for r in trace if r["kind"] in {"reset", "control"}]
            require(len(states) == len(observations) and all(t["integration_sha256"] == p["after_state_sha256"]
                    for t, p in zip(states, observations)), "partial physical/trace state links differ")
        _counts(row["attempts"], stage["limits"])
        require(row["attempts"]["controls"] >= row["controls"]
                and row["attempts"]["native_policy_queries"] == row["attempts"]["fte_queries"] >= row["queries"]
                and row["attempts"]["resets"] <= 1, "partial cell reservation reconciliation differs")
        if row["status"] in COMMITTED:
            require(row["attempts"]["resets"] == 1 and row["attempts"]["controls"] == row["controls"]
                    and row["attempts"]["fte_queries"] == row["queries"], "committed cell has uncertain operations")
        attempts.update(row["attempts"])
        committed.append(dict(observed, endpoint_id=eid, evaluation_root_id=row["evaluation_root_id"],
                              reset_seed=row["reset_seed"], physical_root_sha256=row["physical_root_sha256"],
                              attempts=row["attempts"], physical=physical))
    require(ledger is not None, "committed matrix requires its actual reservation ledger")
    _counts(detail["counts"], stage["limits"])
    _counts(compact["counts"], stage["limits"])
    _counts(ledger["counts"], stage["limits"])
    require(all(attempts[k] <= detail["counts"][k] <= compact["counts"][k] == ledger["counts"][k] for k in core.COUNT_KEYS),
            "partial committed/persisted/latest reservations regress")
    # Hard termination can leave LEDGER newer than the last SHARD_RESULT commit.
    known = ledger["counts"]
    attempted = {r["evaluation_root_id"] for r in committed}
    uncommitted,orphan_physical = [],{}
    for root in spec["evaluation_roots"]:
        rid = root["id"]
        stem = eid + "__" + rid
        files = [n for n in members if n.startswith(stem + "_")
                 and ("TRACE.jsonl" in n or "PHYSICS.jsonl" in n)]
        if files and rid not in attempted:
            for name in files:
                if not name.endswith(("_TRACE.jsonl", "_TRACE.jsonl.gz")):
                    continue
                raw = gzip.decompress(members[name]) if name.endswith(".gz") else members[name]
                # A torn final line is retained, never evidence of commitment.
                for line in raw.splitlines(keepends=True):
                    if not line.endswith(b"\n"):
                        break
                    event = json.loads(line)
                    if event.get("kind") == "reset":
                        actual = event["physical_root_sha256"]
                        require(actual not in spec["forbidden_reset_sha256"] and audit.is_hash(actual)
                                and (not expected or expected[rid] == actual), "uncommitted physical root differs")
                        already = detail["physical_roots"] | orphan_physical
                        require(all(k == rid or v != actual for k,v in already.items())
                                and (rid not in already or already[rid] == actual), "uncommitted physical root aliases another planned root")
                        orphan_physical[rid] = actual
            uncommitted.append(dict(evaluation_root_id=rid, files=files))
            attempted.add(rid)
    # A reservation can precede the first trace byte. The producer is serial;
    # charge the next original root, never replace a root or invent a success.
    residual_reset = known["resets"] - attempts["resets"]
    residual_controls = known["controls"] - attempts["controls"]
    if (residual_reset or residual_controls) and not uncommitted:
        next_root = next((r["id"] for r in spec["evaluation_roots"] if r["id"] not in attempted), None)
        if next_root is not None:
            attempted.add(next_root)
    return dict(rows=committed, attempted_roots=sorted(attempted), physical_roots=detail["physical_roots"] | orphan_physical,
                counts=known, compact_counts=compact["counts"], committed_attempts=dict(attempts),
                unallocated_reservations={k: known[k] - attempts[k] for k in core.COUNT_KEYS},
                pending=ledger.get("pending"), uncommitted_streams=uncommitted, orphan_physical_roots=orphan_physical,
                elapsed_seconds=compact["elapsed_seconds"], producer_status=compact["status"], prefix=prefix,
                active_cap_exceeded=compact["elapsed_seconds"] > stage["active_seconds"])


def reconcile(spec, manifest, states):
    """Numeric report core. states are internal verified adapter output, not receipts."""
    core.frozen_digest(spec)
    require(len(states) == len(spec["shards"]) == 4, "four original shard states required")
    models = [dict(id=e["id"], seed=e["seed"], variant="parent" if e["role"] == "parent" else "lower_rate")
              for e in spec["endpoints"]]
    require({m["id"] for s in manifest["sources"] for m in s["models"]} == {m["id"] for m in models},
            "manifest/frozen endpoint inventory differs")
    rows, shards = [], []
    known,upper = Counter({k:0 for k in core.COUNT_KEYS}),Counter({k:0 for k in core.COUNT_KEYS})
    physical, unavailable = {}, []
    for stage, state in zip(spec["shards"], states):
        eid, = stage["endpoint_ids"]
        require(state["shard"] == stage["id"], "shard state order differs")
        archived = state.get("data")
        submitted = state["save_or_intent"]
        require(archived is None or submitted, "archive lacks actual Save")
        data = archived or {}
        actual = data.get("physical_roots", {})
        require(all(k not in physical or physical[k] == v for k, v in actual.items()), "cross-shard physical pairing differs")
        physical.update(actual)
        require(len(set(physical.values())) == len(physical), "distinct roots share the same physical state")
        evidence = {r["evaluation_root_id"]: r for r in data.get("rows", [])}
        require(len(evidence) == len(data.get("rows", [])) and all(r["endpoint_id"] == eid for r in evidence.values()),
                "duplicate or substituted endpoint rows")
        for root in spec["evaluation_roots"]:
            rid = root["id"]
            row = evidence.get(rid)
            if row is None:
                unknown = submitted and (archived is None or rid in data.get("attempted_roots", []))
                row = dict(endpoint_id=eid, evaluation_root_id=rid, reset_seed=root["reset_seed"],
                           status="TECHNICAL_UNKNOWN" if unknown else "NOT_RUN", committed=False)
            else:
                row = dict(row, committed=row["status"] in COMMITTED)
            require(row["reset_seed"] == root["reset_seed"], "frozen root was replaced")
            rows.append(row)
        require(set(evidence) <= {r["id"] for r in spec["evaluation_roots"]}, "unplanned root row")
        counts = data.get("counts")
        if counts is not None:
            _counts(counts, stage["limits"])
            known.update(counts)
            upper.update(counts)
        elif submitted:
            unavailable.append(stage["id"])
            upper.update(stage["limits"])
        shards.append(dict(state, limits=stage["limits"], active_seconds_cap=stage["active_seconds"],
                           lease_seconds_cap=stage["lease_seconds"]))
    for row in rows:
        if row.get("physical_root_sha256") is not None:
            require(row["physical_root_sha256"] == physical.get(row["evaluation_root_id"]), "row physics differs")
    require(len(rows) == 24, "full original denominator required")
    gate = core.paired_gate(models, spec["evaluation_roots"], rows)
    incomplete = (any(r["status"] in {"TECHNICAL_UNKNOWN", "NOT_RUN"} for r in rows)
                  or any((st.get("data") or {}).get("producer_status") != "COMPLETE" for st in states))
    return dict(status="NATIVE_PARTIAL_CLOSEOUT_REPORT", contract_id=spec["contract_id"], planned_cells=24,
                execution_status="GLOBAL_EXECUTION_INCOMPLETE" if incomplete else "ALL_ORIGINAL_CELLS_COMMITTED",
                successor_admission=False, decision=gate["decision"], analysis=gate, rows=rows,
                outcome_counts=dict(Counter(r["status"] for r in rows)), physical_roots=physical, shards=shards,
                budget=dict(known_reserved_attempts=dict(known), raw_cost_upper=dict(upper),
                            unknown_attempt_shards=unavailable, counts_complete=not unavailable,
                            matrix_limits=spec["limits"],
                            submitted_active_seconds_cap=sum(s["active_seconds"] for s, st in zip(spec["shards"], states) if st["save_or_intent"]),
                            submitted_lease_seconds_cap=sum(s["lease_seconds"] for s, st in zip(spec["shards"], states) if st["save_or_intent"]),
                            recorded_wrapper_elapsed_seconds=sum((st.get("data") or {}).get("elapsed_seconds",0.) for st in states),
                            active_cap_exceeded_shards=[st["shard"] for st in states if (st.get("data") or {}).get("active_cap_exceeded")],
                            elapsed_semantics="Frozen time caps are not claims of actual usage. Wrapper elapsed can include bounded shutdown/finalization; unknown submitted usage remains unconfirmed."),
                limitation="Closeout report only; no NATIVE_AUDIT PASS or successor ticket. Missingness bounds retain all24 cells; unknown is not failure. Partial directional bounds never establish globally complete execution.")


def run(runtime, remote_dir="gdrive:doastra-ab-b-20261110"):
    runtime = Path(runtime)
    spec, manifest = formal.load(runtime)
    states = []
    for stage in spec["shards"]:
        folder = runtime / f"shard_{stage['id']:02d}"
        saved, intent = folder / "SAVE_RESPONSE.json", folder / "SAVE_ATTEMPT.json"
        submitted = saved.exists() or intent.exists()
        state = dict(shard=stage["id"], save_or_intent=submitted, data=None, evidence_gap=None)
        if submitted:
            prepared_path = folder/"SHARD_PREPARED.json"
            prepared = read(prepared_path)
            body = (folder/"notebook.ipynb").read_bytes()
            require(prepared["contract_id"] == spec["contract_id"] and prepared["shard"] == stage["id"]
                    and prepared["ref"] == stage["cloud_ref"] and audit.pinned(body,prepared["notebook"]),
                    "actual submitted preparation differs")
            book = json.loads(body)
            tree = ast.parse("\n".join("".join(c["source"]) for c in book["cells"] if c["cell_type"] == "code"))
            calls = [n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id == "cloud_job"]
            require(len(calls) == 1,"actual submitted notebook entry ambiguous")
            embedded = ast.literal_eval(calls[0].args[0])
            require(all(embedded[k] == v for k,v in spec.items()) and embedded["models_manifest"] == manifest
                    and embedded["active_shard"] == stage["id"], "actual submitted notebook/source contract differs")
            state["prepared_proof"] = audit.proof(prepared_path.read_bytes())
        if saved.exists():
            value = read(saved)
            require(value["ref"] == "/code/" + stage["cloud_ref"] and value["versionNumber"] == 1
                    and type(value["kernelId"]) is int and value["kernelId"] > 0,
                    "original Save binding differs")
            state["save_proof"] = audit.proof(saved.read_bytes())
        if intent.exists():
            value = read(intent)
            require(value["contract_id"] == spec["contract_id"] and value["shard"] == stage["id"]
                    and value["ref"] == stage["cloud_ref"] and value["notebook"] == prepared["notebook"], "Save intent binding differs")
            state["save_intent_proof"] = audit.proof(intent.read_bytes())
        if (folder / "ARCHIVE_ACCEPTANCE.json").exists():
            require(saved.exists(), "archive acceptance has no exact Save response")
            # This checker verifies genuine prior COMPLETE prefixes, but imposes
            # no COMPLETE requirement on the current shard's terminal schema.
            compact, members, proofs = core.accepted_archive(runtime, spec, stage, remote_dir,
                                                            formal.notebook_checker(runtime, manifest))
            prefix = formal.prefix_proofs(runtime, spec, stage["id"])
            state["data"] = partial_data(spec, stage, compact, members, manifest, prefix)
            state["archive_proofs"] = proofs
            state["acceptance_proof"] = audit.proof((folder / "ARCHIVE_ACCEPTANCE.json").read_bytes())
        elif submitted:
            state["evidence_gap"] = "Save or unresolved Save intent exists; no accepted full-byte archive. Actual attempts, physical roots and terminal outcomes unknown."
        else:
            state["evidence_gap"] = "No Save response or Save intent; original shard not submitted."
        states.append(state)
    result = reconcile(spec, manifest, states)
    result["contract_proof"] = audit.proof((runtime / "CONTRACT_FROZEN.json").read_bytes())
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("runtime", type=Path)
    cli.add_argument("--remote-dir", default="gdrive:doastra-ab-b-20261110")
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    require(args.output.name not in {"NATIVE_AUDIT.json", "ARCHIVE_ACCEPTANCE.json", "SHARD_RESULT.json",
                                    "CONTRACT_FROZEN.json", "SAVE_RESPONSE.json", "SAVE_ATTEMPT.json"},
            "output cannot overwrite an authoritative runtime record")
    result = run(args.runtime, args.remote_dir)
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(dict(status=result["status"], execution_status=result["execution_status"], decision=result["decision"])))
