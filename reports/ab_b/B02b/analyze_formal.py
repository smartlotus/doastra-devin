"""Reconcile the formal B bottleneck run from accepted compact and Drive bytes."""
import argparse
import ast
from collections import Counter
import gzip
from hashlib import sha256
import io
import json
import math
from pathlib import Path, PurePosixPath
import subprocess
import tarfile

import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def proof(body):
    return {"bytes": len(body), "sha256": sha256(body).hexdigest()}


def pinned(body, pin):
    return proof(body) == {key: pin[key] for key in ("bytes", "sha256")}


def is_hash(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


class DigestReader:
    def __init__(self, stream, cap):
        self.stream, self.cap = stream, cap
        self.size, self.digest = 0, sha256()

    def read(self, size):
        body = self.stream.read(size)
        self.size += len(body)
        require(self.size <= self.cap, "archive exceeds its declared size")
        self.digest.update(body)
        return body


def archive_members(stream, archive, cap):
    require(0 < archive["bytes"] <= cap, "archive outside frozen cap")
    expected = {row["path"]: row for row in archive["members"]}
    require(len(expected) == len(archive["members"]), "duplicate archive manifest path")
    reader = DigestReader(stream, archive["bytes"])
    found = {}
    with tarfile.open(fileobj=reader, mode="r|") as tar:
        for member in tar:
            name = member.name
            require(member.isfile() and name in expected and name not in found
                    and PurePosixPath(name).name == name and "\\" not in name,
                    f"unexpected archive member {name}")
            require(member.size == expected[name]["bytes"], f"member size differs: {name}")
            body = tar.extractfile(member).read()
            require(pinned(body, expected[name]), f"member bytes differ: {name}")
            found[name] = body
    while reader.read(1024 * 1024):
        pass
    require(set(found) == set(expected), "archive member inventory differs")
    require((reader.size, reader.digest.hexdigest()) == (archive["bytes"], archive["sha256"]),
            "full archive identity differs")
    return found


def trace_summary(body, bounds, horizon, expected=None):
    # Missing compact row implies interrupted work, even if its last line is terminal.
    interrupted = expected is None
    lo, hi = np.asarray(bounds)
    controls, queries = [], 0
    state, observation, queue, terminal = None, None, [], None
    refused = False
    last_query_step = None
    for line in body.splitlines(keepends=True):
        if interrupted and not line.endswith(b"\n"):
            break
        row = json.loads(line)
        kind = row["kind"]
        require(terminal is None, "extra event after trace terminal")
        if kind == "reset":
            require(state is None and row["step"] == 0, "duplicate or misplaced reset")
            state = row
            observation = row["observation_sha256"]
            require(is_hash(row["physical_root_sha256"]) and is_hash(observation)
                    and is_hash(row["integration_sha256"]), "reset hashes malformed")
            require(row["initially_successful"] == (row["dxy_m"] <= .015 and abs(row["yaw_deg"]) <= 5),
                    "initial success predicate differs")
        elif kind == "query":
            require(state is not None and not queue and not refused and not state["initially_successful"]
                    and (not controls or not (controls[-1]["success"] or controls[-1]["truncated"]))
                    and len(controls) < horizon and row["step"] == len(controls) and row["step"] % 6 == 0
                    and row["step"] != last_query_step and row["seed"] is None
                    and row["observation_sha256"] == observation, "FTE H6 query boundary differs")
            action = np.asarray(row["raw"], dtype="<f4")
            lanes = min(6, horizon - len(controls))
            require(action.shape == (6, 2) and np.isfinite(action).all() and row["eligible_lanes"] == lanes
                    and sha256(action.tobytes()).hexdigest() == row["raw_sha256"] == row["served_sha256"],
                    "FTE action bytes or H6 padding differ")
            queue = list(action[:lanes])
            last_query_step = row["step"]
            queries += 1
        elif kind in ("control", "envelope_refusal"):
            require(bool(queue) and not refused and row["step"] == len(controls) + 1
                    and (not controls or not (controls[-1]["success"] or controls[-1]["truncated"])),
                    "control outside H6 queue or after native termination")
            action = np.asarray(row["action" if kind == "control" else "physical_xy_m"], dtype="<f4")
            require(np.array_equal(action, queue.pop(0)), "executed/refused lane differs from FTE action")
            legal = bool(np.all((action >= lo) & (action <= hi)))
            require(legal == (kind == "control"), "action envelope verdict differs")
            if kind == "envelope_refusal":
                refused = True
            else:
                observation = row["observation_sha256"]
                require(is_hash(observation) and is_hash(row["integration_sha256"])
                        and math.isfinite(row["dxy_m"]) and math.isfinite(row["yaw_deg"])
                        and row["success"] == (row["dxy_m"] <= .015 and abs(row["yaw_deg"]) <= 5)
                        and (not row["truncated"] or row["step"] == horizon), "native control verdict differs")
                controls.append(row)
        elif kind == "technical":
            terminal = "TECHNICAL_UNKNOWN"
        elif kind == "terminal":
            terminal = row["status"]
            valid = ("ACTION_OUT_OF_ENVELOPE" if refused else
                     "INELIGIBLE_INITIAL" if state and state["initially_successful"] else
                     "SUCCESS" if controls and controls[-1]["success"] else
                     "TIMEOUT" if controls and controls[-1]["truncated"] else None)
            require(terminal == valid and valid is not None, "terminal status differs")
        else:
            raise ValueError(f"unknown trace event {kind}")
    physical = state["physical_root_sha256"] if state else None
    if expected is not None:
        require(terminal == expected["status"] and queries == expected["queries"], "trace/result status or queries differ")
        require(physical == expected["physical_root_sha256"] or (physical is None and terminal == "TECHNICAL_UNKNOWN"),
                "trace/result reset identity differs")
        # Native step can finish before observation logging fails.
        allowed = (len(controls), len(controls)+1) if terminal == "TECHNICAL_UNKNOWN" else (len(controls),)
        require(expected["controls"] in allowed, "trace/result controls differ")
    last = controls[-1] if controls else state
    poses = [state, *controls] if state else controls
    position_step = next((r["step"] for r in poses if r["dxy_m"] <= .015), None)
    orientation_step = next((r["step"] for r in poses if abs(r["yaw_deg"]) <= 5), None)
    joint_step = next((r["step"] for r in poses if r["dxy_m"] <= .015 and abs(r["yaw_deg"]) <= 5), None)
    plateau = 0
    for row in reversed(controls):
        if abs(row["dxy_m"] - last["dxy_m"]) > 1e-9 or abs(row["yaw_deg"] - last["yaw_deg"]) > 1e-6:
            break
        plateau += 1
    return dict(status=terminal if expected else "TECHNICAL_UNKNOWN", trace_terminal=terminal,
                controls=len(controls), queries=queries, physical_root_sha256=physical,
                final_dxy_m=last["dxy_m"] if last else None,
                final_abs_yaw_deg=abs(last["yaw_deg"]) if last else None,
                best_dxy_m=min((r["dxy_m"] for r in controls), default=None),
                best_abs_yaw_deg=min((abs(r["yaw_deg"]) for r in controls), default=None),
                first_position_threshold_step=position_step, first_orientation_threshold_step=orientation_step,
                first_joint_threshold_step=joint_step, terminal_scalar_error_plateau_controls=plateau)


def check_fit(fit, indices):
    require(fit["beta"] == .02 and fit["batch_size"] == 16 and fit["optimizer_updates"] == 0
            and fit["native_policy_queries"] == 0 and fit["elapsed_seconds"] >= 0, "offline fit execution differs")
    require(set(fit["partitions"]) == set(indices), "offline fit partition inventory differs")
    for name, order in indices.items():
        row = fit["partitions"][name]
        n = len(order) * 12
        require((row["windows"], row["scalar_xy_elements"]) == (len(order), n)
                and row["indices_sha256"] == sha256(order.tobytes()).hexdigest()
                and is_hash(row["normalized_predictions_sha256"]) and row["elapsed_seconds"] >= 0,
                "offline fit partition counts/identity differ")
        for total, mean in (("normalized_smooth_l1_sum", "normalized_smooth_l1_mean"),
                            ("physical_abs_xy_error_sum_mm", "physical_xy_mae_mm")):
            require(math.isfinite(row[total]) and row[total] >= 0 and math.isclose(row[total]/n, row[mean]),
                    "offline fit mean differs from sum")
        require(math.isfinite(row["normalized_prediction_sum"]) and math.isfinite(row["normalized_target_sum"]),
                "offline fit sums are nonfinite")


def rng_metadata(payload):
    import torch
    cpu, cuda = payload["torch_cpu_rng"], payload["torch_cuda_rng"]
    require(isinstance(cuda, list) and bool(cuda), "checkpoint CUDA RNG list must be nonempty")

    def describe(value):
        require(isinstance(value, torch.Tensor) and value.device.type == "cpu" and value.dtype == torch.uint8
                and value.ndim == 1 and value.numel() > 0, "checkpoint RNG state must be a nonempty CPU uint8 vector")
        return dict(shape=list(value.shape), dtype="uint8", sha256=sha256(value.contiguous().numpy().tobytes()).hexdigest())

    return dict(cpu=describe(cpu), cuda=[describe(value) for value in cuda], cuda_device_count=len(cuda))


def check_checkpoint(body, endpoint, spec, train, step, loss, metadata=None):
    import torch
    # Checkpoint has NumPy sampler data in addition to tensor/primitive fields.
    numpy_core = getattr(np, "_core", None) or np.core
    reconstruct = numpy_core.multiarray._reconstruct
    allowed = [np.ndarray, np.dtype, type(np.dtype("int64")), reconstruct,
               (reconstruct, "numpy.core.multiarray._reconstruct"),
               (reconstruct, "numpy._core.multiarray._reconstruct")]
    with torch.serialization.safe_globals(allowed):
        payload = torch.load(io.BytesIO(body), map_location="cpu", weights_only=True)
    binding = payload["binding"]
    identity = dict(contract_id=spec["contract_id"], input_sha256=spec["input_manifest_sha256"],
                    arm=endpoint["arm"], seed=endpoint["seed"])
    require(payload["schema"] == "ab-b-bottleneck-training-v1" and binding == dict(
        identity=identity, total_updates=1000, batch_size=16, indices_sha256=sha256(train.tobytes()).hexdigest(),
        optimizer="AdamW", lr=3e-4, weight_decay=0., smooth_l1_beta=.02, grad_clip=10.), "checkpoint binding differs")
    require(payload["step"] == step and payload["presentations"] == step*16 and payload["loss"] == loss
            and is_hash(payload["frozen_fingerprint"]), "checkpoint optimizer dose or frozen identity differs")
    rng = np.random.default_rng(endpoint["seed"])
    permutation = rng.permutation(train)
    epochs, cursor = divmod(step*16, len(train))
    for _ in range(epochs):
        permutation = rng.permutation(train)
    require(np.array_equal(permutation, payload["sampler_permutation"]) and cursor == payload["sampler_cursor"]
            and rng.bit_generator.state == payload["numpy_rng"], "checkpoint sampler stream differs")
    trainable = payload["trainable"]
    width = 384 if endpoint["arm"] == "FTE384" else 256
    shapes = {f"head.{layer}.{part}": shape for layer, weight, bias in (
        (0, (width,266), (width,)), (1, (width,), (width,)), (3, (width,width), (width,)),
        (4, (width,), (width,)), (6, (12,width), (12,))) for part, shape in (("weight",weight),("bias",bias))}
    if endpoint["arm"] == "FTE256-V":
        shapes.update({"rgb_encoder.adapter.down.weight": (115,512,1,1),
                       "rgb_encoder.adapter.up.weight": (512,115,1,1)})
    require(set(trainable) == set(shapes) and all(t.dtype == torch.float32 and t.shape == shapes[name]
            and torch.isfinite(t).all().item() for name,t in trainable.items()), "checkpoint trainable payload differs")
    optim = payload["optimizer"]
    states = optim["state"]
    group, = optim["param_groups"]
    order = group["params"]
    require(len(order) == len(trainable) and len(set(order)) == len(order)
            and group["lr"] == 3e-4 and group["weight_decay"] == 0.
            and (set(states) == set(order) if step else not states),
            "checkpoint optimizer counters differ")
    rng = rng_metadata(payload)
    if metadata is not None:
        metadata.update(rng)
    for parameter_id, value in zip(order, trainable.values()):
        if step:
            state = states[parameter_id]
            require(state["step"].item() == step and all(state[key].shape == value.shape
                    and torch.isfinite(state[key]).all().item() for key in ("exp_avg", "exp_avg_sq")),
                    "checkpoint optimizer moment differs")
    return payload["frozen_fingerprint"]


def audit_shard(spec, stage, compact, members, indices):
    require(compact["contract_id"] == spec["contract_id"] and compact["shard"] == stage["id"], "wrong shard identity")
    require(json.loads(members["TERMINAL.json"]) == {k: v for k, v in compact.items() if k != "archive"},
            "compact and archived terminal differ")
    pin = compact.get("matrix_detail")
    if pin:
        require(pin["path"] == "SHARD_RESULT.json" and pinned(members[pin["path"]], pin), "full matrix digest differs")
        detail = json.loads(members[pin["path"]])
        require((detail["contract_id"], detail["shard"], detail["diagnostic_type"]) == (
            spec["contract_id"], stage["id"], "bottleneck_formal"), "wrong archived matrix")
        for key in ("endpoints", "evaluations", "not_run_endpoints", "not_run_evaluations"):
            require(compact[key+"_count"] == len(detail[key]), f"compact matrix count differs: {key}")
        require(compact["physical_roots"] == detail["physical_roots"], "compact physical registry differs")
    else:
        require(compact["status"] != "COMPLETE", "complete shard is missing its matrix")
        detail = dict(endpoints=[], evaluations=[], physical_roots={})
    endpoints = {e["id"]: e for e in spec["endpoints"] if e["id"] in stage["endpoint_ids"]}
    roots = {r["id"]: r["reset_seed"] for r in spec["evaluation_roots"]}
    planned = {(e,r): f"{e}__{r}_fte6_TRACE.jsonl.gz" for e in endpoints for r in roots}
    endpoint_rows = {}
    rng_topology = None
    for row in detail["endpoints"]:
        eid = row["id"]
        require(eid in endpoints and eid not in endpoint_rows and all(row[k] == v for k,v in endpoints[eid].items()),
                "unplanned or repeated endpoint")
        endpoint_rows[eid] = row
        for phase in ("initial_fit", "final_fit"):
            if phase in row:
                check_fit(row[phase], indices)
        training = row["training"]
        if training["status"] in ("COMPLETE", "PAUSED"):
            step = training["step"]
            require(0 <= step <= 1000 and training["presentations"] == step*16 and "initial_fit" in row,
                    "endpoint training progress differs")
            if training["status"] == "COMPLETE":
                require(step == 1000, "completed endpoint must have fixed 1000 updates")
            path = PurePosixPath(training["checkpoint_path"])
            require(path.parts[:2] == ("endpoints", eid) and len(path.parts) == 3 and path.suffix == ".pt",
                    "checkpoint outside endpoint directory")
            body = members["__".join(path.parts)]
            require(pinned(body, row["checkpoint"]), "checkpoint proof differs")
            pointer = json.loads(members[f"endpoints__{eid}__LATEST.json"])
            require(pointer == dict(path=path.name, step=step, sha256=row["checkpoint"]["sha256"]), "checkpoint pointer differs")
            metadata = {}
            row["frozen_fingerprint"] = check_checkpoint(body, endpoints[eid], spec, indices["train"], step,
                                                        training["loss"], metadata)
            row["checkpoint_rng"] = metadata
            topology = [metadata["cpu"]["shape"], [state["shape"] for state in metadata["cuda"]]]
            require(rng_topology is None or topology == rng_topology, "checkpoint RNG topology differs within shard")
            rng_topology = topology
        if compact["status"] == "COMPLETE":
            require(training["status"] == "COMPLETE" and "final_fit" in row, "complete matrix has incomplete endpoint")
    evaluated = {}
    raw_counts = Counter()
    for row in detail["evaluations"]:
        cell = (row["endpoint_id"], row["evaluation_root_id"])
        require(cell in planned and cell not in evaluated and row["arm"] == "fte6"
                and row["reset_seed"] == roots[cell[1]] and row["root_id"] == f"{cell[0]}__{cell[1]}"
                and row["nfe"] == 0, "wrong or repeated evaluation cell")
        require(endpoint_rows[cell[0]]["training"]["status"] == "COMPLETE" and "final_fit" in endpoint_rows[cell[0]],
                "evaluation lacks a fully trained endpoint and final fit")
        name = planned[cell]
        if "compressed_trace" in row:
            require(row["trace_file"] == name and pinned(members[name], row["compressed_trace"]), "compressed trace differs")
        else:
            require(compact["status"] != "COMPLETE", "complete cell lacks compressed proof")
        raw = gzip.decompress(members[name])
        require(proof(raw) == dict(bytes=row["trace_bytes"], sha256=row["trace_sha256"]), "raw trace differs")
        observed = trace_summary(raw, spec["action_bounds_m"], spec["evaluation"]["controls_per_episode"], row)
        physical = observed["physical_root_sha256"]
        if observed["status"] != "TECHNICAL_UNKNOWN":
            require(physical == detail["physical_roots"].get(cell[1]) and physical not in spec["forbidden_reset_sha256"],
                    "registered fresh physical pairing differs")
        attempts = row["attempts"]
        require(attempts["teacher_queries"] == attempts["teacher_nfe"] == attempts["optimizer_updates"] == 0
                and attempts["physics_steps"] == 50*attempts["controls"] and attempts["resets"] <= 1
                and attempts["controls"] >= row["controls"] and attempts["fte_queries"] >= row["queries"],
                "evaluation reservation accounting differs")
        if observed["status"] != "TECHNICAL_UNKNOWN":
            require((attempts["resets"], attempts["controls"], attempts["fte_queries"]) == (1,row["controls"],row["queries"]),
                    "valid episode attempt counts differ")
        raw_counts.update(attempts)
        evaluated[cell] = dict(observed, endpoint_id=cell[0], root_id=cell[1], attempts=attempts)
    for cell, name in planned.items():
        if cell in evaluated:
            continue
        if name in members:
            try:
                raw = gzip.decompress(members[name])
                partial = trace_summary(raw, spec["action_bounds_m"], spec["evaluation"]["controls_per_episode"])
                partial["raw_trace"] = proof(raw)
            except (OSError, EOFError):
                partial = dict(status="TECHNICAL_UNKNOWN", trace_gzip_incomplete=True)
            evaluated[cell] = dict(partial, endpoint_id=cell[0], root_id=cell[1], uncommitted_trace=True)
        else:
            evaluated[cell] = dict(status="NOT_RUN", endpoint_id=cell[0], root_id=cell[1])
    require(all(name in planned.values() for name in members if name.endswith("_TRACE.jsonl.gz")), "unplanned trace archive member")
    physical = detail["physical_roots"]
    require(set(physical) <= set(roots) and len(set(physical.values())) == len(physical)
            and not set(physical.values()) & set(spec["forbidden_reset_sha256"]), "physical root registry differs")
    counts = compact["counts"]
    require(set(counts) <= set(stage["limits"]) and all(type(v) is int and 0 <= v <= stage["limits"][k]
            for k,v in counts.items()) and counts.get("teacher_queries", 0) == counts.get("teacher_nfe", 0) == 0,
            "shard attempted budget differs")
    if "LEDGER.json" in members:
        ledger = json.loads(members["LEDGER.json"])
        require(ledger["contract_id"] == spec["contract_id"] and ledger["counts"] == counts
                and ledger["pending"] == compact["pending"], "archived ledger differs")
    train_steps = sum(row["training"].get("step") or 0 for row in endpoint_rows.values())
    raw_counts["optimizer_updates"] = train_steps
    require(all(counts.get(key,0) >= value for key,value in raw_counts.items()), "committed rows exceed attempt ledger")
    require(counts.get("physics_steps", 0) == 50 * counts.get("controls", 0), "ledger physics step accounting differs")
    if pin:
        committed = {(row["endpoint_id"], row["evaluation_root_id"]) for row in detail["evaluations"]}
        require(detail["not_run_endpoints"] == [eid for eid in stage["endpoint_ids"] if eid not in endpoint_rows]
                and {(row["endpoint_id"],row["evaluation_root_id"]) for row in detail["not_run_evaluations"]}
                == set(planned) - committed, "matrix missing-cell inventory differs")
    if compact["status"] == "COMPLETE":
        require(len(detail["evaluations"]) == len(planned) and len(endpoint_rows) == len(endpoints)
                and set(physical) == set(roots) and "LEDGER.json" in members
                and not compact["pending"] and not compact["failure"]
                and counts == dict(raw_counts) and not detail["not_run_endpoints"] and not detail["not_run_evaluations"],
                "complete status is inconsistent with matrix or ledger")
    return dict(shard=stage["id"], status=compact["status"], counts=counts, elapsed_seconds=compact["elapsed_seconds"],
                pending=compact["pending"], physical_roots=physical, endpoints=list(endpoint_rows.values()),
                evaluations=list(evaluated.values()), archive=proof_summary(compact["archive"]))


def proof_summary(archive):
    return dict(bytes=archive["bytes"], sha256=archive["sha256"], members_verified=len(archive["members"]))


OUTCOME = {"SUCCESS": 1, "TIMEOUT": 0, "ACTION_OUT_OF_ENVELOPE": 0}


def pair_rows(candidate, baseline):
    """All planned roots stay in the denominator of worst/best-case bounds."""
    require(len(candidate) == len(baseline) and len(candidate) > 0, "pair denominator differs")
    cells, known, lower, upper = Counter(), 0, 0, 0
    for a_status, b_status in zip(candidate, baseline):
        a, b = OUTCOME.get(a_status), OUTCOME.get(b_status)
        cells[f"{a_status}/{b_status}"] += 1
        lower += (0 if a is None else a) - (1 if b is None else b)
        upper += (1 if a is None else a) - (0 if b is None else b)
        known += a is not None and b is not None
    n = len(candidate)
    wins = sum(OUTCOME.get(a) == 1 and OUTCOME.get(b) == 0 for a,b in zip(candidate, baseline))
    losses = sum(OUTCOME.get(a) == 0 and OUTCOME.get(b) == 1 for a,b in zip(candidate, baseline))
    return dict(planned_pairs=n, known_pairs=known, unknown_pairs=n-known,
                wins=wins, losses=losses, status_cells=dict(cells),
                known_pair_difference=(wins-losses)/known if known else None,
                full_denominator_bounds=[lower/n, upper/n])


def analyze_pairs(spec, shards):
    roots = [r["id"] for r in spec["evaluation_roots"]]
    cells, physical, frozen = {}, {}, {}
    for shard in shards:
        for endpoint in shard["endpoints"]:
            if "frozen_fingerprint" in endpoint:
                family = "visual" if endpoint["arm"] == "FTE256-V" else "plain"
                require(frozen.setdefault(family, endpoint["frozen_fingerprint"]) == endpoint["frozen_fingerprint"],
                        "frozen encoder fingerprint changed across paired endpoints")
        for root, digest in shard["physical_roots"].items():
            require(root not in physical or physical[root] == digest, "cross-seed physical root pairing differs")
            require(digest not in physical.values() or physical.get(root) == digest, "cross-seed duplicate physical root")
            physical[root] = digest
        for row in shard["evaluations"]:
            key = (row["endpoint_id"], row["root_id"])
            require(key not in cells, "duplicate evaluation across shards")
            cells[key] = row["status"]
    seeds = sorted({e["seed"] for e in spec["endpoints"]})
    endpoint_ids = {(e["seed"],e["arm"]): e["id"] for e in spec["endpoints"]}
    require(len(seeds) == 2 and len(endpoint_ids) == 6, "two-seed, three-arm matrix required")

    def outcomes(seed, arm):
        eid = endpoint_ids[seed, arm]
        return [cells.get((eid,root), "NOT_RUN") for root in roots]

    contrasts = {}
    for arm in ("FTE384", "FTE256-V"):
        per_seed = {str(seed): pair_rows(outcomes(seed, arm), outcomes(seed,"FTE256")) for seed in seeds}
        values = list(per_seed.values())
        bounds = [sum(row["full_denominator_bounds"][i] for row in values)/2 for i in range(2)]
        contrasts[arm] = dict(per_seed=per_seed, equal_seed_full_denominator_bounds=bounds,
                              equal_seed_known_pair_difference=(sum(r["known_pair_difference"] for r in values)/2
                                                               if all(r["known_pairs"] for r in values) else None),
                              both_seed_differences_positive_under_missingness=all(
                                  row["full_denominator_bounds"][0] > 0 for row in values))
    signals = [arm for arm, contrast in contrasts.items() if contrast["both_seed_differences_positive_under_missingness"]]
    all_known = all(value in OUTCOME for value in cells.values()) and len(cells) == len(roots)*6
    decision = ("BOTH_IMPROVE_BOTTLENECK_AMBIGUOUS" if len(signals) == 2 else
                "CAPACITY_DEVELOPMENT_SIGNAL" if signals == ["FTE384"] else
                "VISUAL_ADAPTATION_DEVELOPMENT_SIGNAL" if signals else
                "NO_DIRECTIONAL_DEVELOPMENT_SIGNAL" if all_known else "INCOMPLETE_OR_INELIGIBLE")
    endpoint_status = {e["id"]: dict(Counter(outcomes(e["seed"],e["arm"]))) for e in spec["endpoints"]}
    return dict(contrasts=contrasts, endpoint_status=endpoint_status, matched_physical_roots=len(physical),
                complete_outcomes=all_known, decision=decision,
                unknown_statuses=["INELIGIBLE_INITIAL", "TECHNICAL_UNKNOWN", "NOT_RUN"],
                scope="Two-seed paired development diagnosis, with no independent confirmation or teacher re-admission.")


def manifest_indices(manifest):
    groups = {"train": [], "validation": []}
    offset = 0
    for row in manifest["episodes"]:
        count = row["h6_windows"]
        groups[row["partition"]].extend(range(offset, offset + count))
        offset += count
    require((len(groups["train"]), len(groups["validation"])) == (945, 223), "historical window partition differs")
    return {key: np.asarray(value, dtype="<i8") for key,value in groups.items()}


def check_extraction(extracted, qualified):
    pinned_fields = ("status", "tensor_shapes", "tensor_sha256", "train_windows", "diagnostic_windows",
                     "roots", "anchors", "learner_fields", "teacher_queries", "new_controls")
    require(all(extracted[key] == qualified[key] for key in pinned_fields),
            "formal features/labels or window order differ from the accepted GPU qualification")
    require((extracted["train_windows"], extracted["diagnostic_windows"]) == (945,223)
            and all(is_hash(v) for v in extracted["tensor_sha256"].values())
            and math.isfinite(extracted["elapsed_seconds"]) and extracted["elapsed_seconds"] >= 0,
            "feature extraction receipt malformed")
    return {key: extracted[key] for key in ("tensor_shapes", "tensor_sha256", "elapsed_seconds")}


def verify_notebook_binding(folder, compute, spec, stage, prior):
    body = (folder / "notebook.ipynb").read_bytes()
    prepared = json.loads((folder / "SHARD_PREPARED.json").read_bytes())
    transfer = json.loads((folder / "drive_relay" / "TRANSFER_ATTEMPT.json").read_bytes())
    require(pinned(body, prepared["notebook"]) and transfer["notebook_sha256"] == prepared["notebook"]["sha256"]
            and transfer["compute"] == compute, "prepared notebook or exact provider comparison differs")
    notebook = json.loads(body)
    tree = ast.parse("\n".join("".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"))
    matches = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
               and isinstance(node.func, ast.Name) and node.func.id == "cloud_job"]
    require(len(matches) == 1, "ambiguous cloud entry in notebook")
    runtime = ast.literal_eval(matches[0].args[0])
    require(runtime["active_shard"] == stage["id"] and all(runtime[key] == value for key,value in spec.items()),
            "notebook frozen contract binding differs")
    if spec.get("partition_mode") == "endpoint":
        require(runtime["prefix"] == spec["completed_seed_group"]["compact"]
                and runtime["expected_paired_roots"] == spec["expected_paired_roots"],
                "remaining endpoint did not bind the completed seed group's physical roots")
    elif stage["id"] == 2:
        prior_body, prior_compact = prior
        require(runtime["prefix"] == proof(prior_body)
                and runtime["expected_paired_roots"] == prior_compact["physical_roots"],
                "second seed did not bind the first archived physical roots")


def completed_seed_group(project, spec):
    pin = spec["completed_seed_group"]
    documents = {}
    for name in ("compact", "acceptance", "audit"):
        path = (project / pin[name+"_path"]).resolve()
        require(path.is_relative_to(project.resolve()), "completed group evidence escapes project")
        body = path.read_bytes()
        require(pinned(body, pin[name]), f"completed group {name} digest differs")
        documents[name] = json.loads(body)
    compact, acceptance, audit = (documents[key] for key in ("compact", "acceptance", "audit"))
    require(all(doc["contract_id"] == pin["contract_id"] for doc in documents.values())
            and compact["status"] == "COMPLETE" and compact["shard"] == 1
            and compact["counts"]["optimizer_updates"] == 3000 and compact["evaluations_count"] == 60
            and compact["elapsed_seconds"] == pin["elapsed_seconds"]
            and acceptance["status"] == "B02A_SHARD_ARCHIVED" and acceptance["shard"] == 1
            and acceptance["provider_readback"] == "FULL_BYTE_SHA256_PASS"
            and acceptance["compact_result"] == pin["compact"]
            and acceptance["uploaded"]["provider_readback"] == "FULL_BYTE_SHA256_PASS"
            and all(acceptance["uploaded"][key] == compact["archive"][key] for key in ("bytes", "sha256"))
            and len(audit["shards"]) == 1, "completed seed group lacks accepted complete evidence")
    row, = audit["shards"]
    expected = spec["expected_paired_roots"]
    require(row["shard"] == 1 and row["status"] == "COMPLETE" and row["counts"] == compact["counts"]
            and row["elapsed_seconds"] == pin["elapsed_seconds"] and len(row["evaluations"]) == 60
            and len(row["endpoints"]) == 3 and len(expected) == len(set(expected.values())) == 20
            and row["physical_roots"] == compact["physical_roots"] == expected
            and all(row["archive"][key] == compact["archive"][key] for key in ("bytes", "sha256")),
            "completed audit matrix differs from accepted compact")
    endpoints = {endpoint["id"]: endpoint for endpoint in spec["endpoints"] if endpoint["seed"] == 954111001}
    roots = {root["id"] for root in spec["evaluation_roots"]}
    require(set(expected) == roots and {endpoint["id"] for endpoint in row["endpoints"]} == set(endpoints),
            "completed endpoint/root roster differs")
    for endpoint in row["endpoints"]:
        require(all(endpoint[key] == value for key,value in endpoints[endpoint["id"]].items())
                and endpoint["training"]["status"] == "COMPLETE" and endpoint["training"]["step"] == 1000
                and endpoint["training"]["presentations"] == 16000, "completed endpoint training differs")
    cells = [(item["endpoint_id"],item["root_id"]) for item in row["evaluations"]]
    require(len(set(cells)) == 60 and set(cells) == {(endpoint,root) for endpoint in endpoints for root in roots}
            and all(item["status"] in OUTCOME and item["physical_root_sha256"] == expected[item["root_id"]]
                    for item in row["evaluations"]), "completed seed group evaluation pairing differs")
    return dict(row, source_contract_id=pin["contract_id"])


def aggregate_results(spec, shards, predecessor, qualified, missing):
    matrix = ([predecessor] if predecessor else []) + [dict(row, source_contract_id=spec["contract_id"]) for row in shards]
    current_active = sum(row["elapsed_seconds"] for row in shards)
    predecessor_active = predecessor["elapsed_seconds"] if predecessor else 0
    active = current_active + predecessor_active
    prior_bound = sum(attempt["active_seconds_upper_bound"] for attempt in spec["prior_attempts"])
    qualification_seconds = qualified["elapsed_seconds"]
    require(qualification_seconds == spec["stage_cost"]["qualification_actual_seconds"]
            and prior_bound == spec["stage_cost"]["prior_failed_lease_upper_seconds"],
            "qualification elapsed charge differs")
    total_upper = active + qualification_seconds + prior_bound
    cap = spec["parent_stage_seconds_cap"]
    return dict(contract_id=spec["contract_id"], missing_unaccepted_shards=missing, shards=shards, matrix_shards=matrix,
                cumulative_attempts=dict(sum((Counter(row["counts"]) for row in matrix), Counter())),
                timing=dict(formal_observed_active_seconds=active, current_contract_formal_active_seconds=current_active,
                            completed_seed_group_active_seconds=predecessor_active,
                            qualification_003_actual_seconds=qualification_seconds,
                            qualification_002_conservative_upper_seconds=prior_bound,
                            observed_stage_actual_seconds=active+qualification_seconds,
                            observed_stage_conservative_upper_seconds=total_upper,
                            observed_stage_remaining_under_upper_seconds=cap-total_upper,
                            stage_cap_seconds=cap, all_formal_shards_accounted=not missing),
                analysis=analyze_pairs(spec, matrix))


def run(runtime, manifest, remote_dir, qualification=None):
    spec = json.loads((runtime / "CONTRACT_FROZEN.json").read_bytes())
    identity = {k:v for k,v in spec.items() if k != "contract_id"}
    require(sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == spec["contract_id"],
            "formal contract digest differs")
    require(spec["schema"] == "ab-b-bottleneck-formal-frozen-v1" and spec["execution_enabled"] is True,
            "frozen formal contract required")
    raw_manifest = manifest.read_bytes()
    require(sha256(raw_manifest).hexdigest() == spec["input_manifest_sha256"], "input manifest digest differs")
    indices = manifest_indices(json.loads(raw_manifest))
    qualification = qualification or (runtime.parent / "bottleneck_qualification_003" / "shard_01"
                                     / "drive_relay" / "AB_B_B02A_RESULT.json")
    qualification_body = qualification.read_bytes()
    require(pinned(qualification_body, spec["qualification_compact"]), "qualification compact digest differs")
    qualified = json.loads(qualification_body)
    require(qualified["contract_id"] == spec["stage_cost"]["contract_id"]
            and qualified["status"] == "BOTTLENECK_REAL_GPU_QUALIFICATION_PASS", "wrong GPU qualification")
    predecessor = None
    if spec.get("partition_mode") == "endpoint":
        predecessor = completed_seed_group(runtime.parents[2], spec)
        selected_ids = [endpoint for stage in spec["shards"] for endpoint in stage["endpoint_ids"]]
        require(len(spec["shards"]) == 3 and all(len(stage["endpoint_ids"]) == 1 for stage in spec["shards"])
                and len(set(selected_ids)) == 3 and set(selected_ids) == {
                    endpoint["id"] for endpoint in spec["endpoints"] if endpoint["seed"] == 954111002},
                "remaining contract must contain all three second-seed endpoints")
    shards, missing, prior = [], [], None
    for stage in spec["shards"]:
        folder = runtime / f"shard_{stage['id']:02d}"
        acceptance_path = folder / "ARCHIVE_ACCEPTANCE.json"
        if not acceptance_path.is_file():
            missing.append(stage["id"])
            continue
        require(not missing, "later shard has an archive without the first accepted shard")
        acceptance = json.loads(acceptance_path.read_bytes())
        receipt_body = (folder / "drive_relay" / "TRANSFER_RECEIPT.json").read_bytes()
        receipt = json.loads(receipt_body)
        body = (folder / "drive_relay" / "AB_B_B02A_RESULT.json").read_bytes()
        compact = json.loads(body)
        upload = acceptance["uploaded"]
        compute = acceptance["compute"]
        archive = compact["archive"]
        require(acceptance["status"] == "B02A_SHARD_ARCHIVED" and acceptance["contract_id"] == spec["contract_id"]
                and acceptance["shard"] == stage["id"] and acceptance["provider_readback"] == "FULL_BYTE_SHA256_PASS"
                and pinned(receipt_body, acceptance["publication"]) and receipt["compute"] == compute
                and receipt["uploaded"] == upload and receipt["status"] == "FULL_BYTE_SHA256_PASS"
                and upload["provider_readback"] == "FULL_BYTE_SHA256_PASS" and pinned(body, acceptance["compact_result"])
                and all(upload[k] == archive[k] for k in ("bytes", "sha256"))
                and PurePosixPath(upload["name"]).name == upload["name"] and "\\" not in upload["name"],
                "accepted compact/Drive identity differs")
        require(compute["ref"] == stage["cloud_ref"] and compute["version"] == 1
                and compute["provider_status"] == "COMPLETE" and compute["automatic_replay"] is False,
                "accepted provider Save identity differs")
        verify_notebook_binding(folder, compute, spec, stage, prior)
        with subprocess.Popen(["rclone", "cat", "--contimeout", "15s", "--timeout", "60s", "--retries", "1",
                               f"{remote_dir.rstrip('/')}/{upload['name']}"],
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as process:
            try:
                members = archive_members(process.stdout, archive, stage["archive_cap_bytes"])
                require(process.wait() == 0, "Drive byte stream failed")
            finally:
                if process.poll() is None:
                    process.kill()
        result = audit_shard(spec, stage, compact, members, indices)
        if "FEATURE_EXTRACTION.json" in members:
            result["feature_extraction"] = check_extraction(json.loads(members["FEATURE_EXTRACTION.json"]),
                                                            qualified["feature_extraction"])
        else:
            require(result["status"] != "COMPLETE" and not result["endpoints"],
                    "formal endpoint lacks archived feature extraction")
        result.update(drive_file_id=upload["file_id"], compute=compute)
        shards.append(result)
        prior = (body, compact)
    return aggregate_results(spec, shards, predecessor, qualified, missing)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--remote-dir", default="gdrive:doastra-ab-b-20261110")
    parser.add_argument("--qualification", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(run(args.runtime, args.manifest, args.remote_dir, args.qualification), indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x", encoding="utf8") as stream:
            stream.write(report + "\n")
    else:
        print(report)


if __name__ == "__main__":
    main()
