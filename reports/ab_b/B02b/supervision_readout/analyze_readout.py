"""Independent RAM-stream audit of historical supervision readout archives."""
import argparse
import ast
from hashlib import sha256
import io
import json
from pathlib import Path, PurePosixPath
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import analyze_formal as audit
from analyze_complete import verify_embedded_sources


def read(path):
    return json.loads(path.read_bytes())


def no_elapsed(value):
    if isinstance(value, dict):
        return {key: no_elapsed(item) for key, item in value.items() if key != "elapsed_seconds"}
    if isinstance(value, list):
        return [no_elapsed(item) for item in value]
    return value


def check_parent(spec, parent_path=None):
    """Bind the compact source roster to the actual immutable parent matrix."""
    parent_path = parent_path or Path(__file__).resolve().parent.parent / "FULL_MATRIX_001.json"
    body = parent_path.read_bytes()
    audit.require(audit.pinned(body, spec["parent_matrix_proof"]), "actual parent matrix bytes differ")
    parent = json.loads(body)
    sources = spec["readout_sources"]
    shards = parent["matrix_shards"]
    audit.require(len(sources) == len(shards) == 4, "parent source shard roster differs")
    fields = ("id", "arm", "seed", "training", "checkpoint", "final_fit", "frozen_fingerprint")
    endpoint_count = 0
    for source, shard in zip(sources, shards):
        audit.require(source["source_contract_id"] == shard["source_contract_id"]
                      and all(source["archive"][key] == shard["archive"][key] for key in ("bytes", "sha256")),
                      "parent source contract/archive identity differs")
        expected = [{key: endpoint[key] for key in fields} for endpoint in shard["endpoints"]]
        audit.require(source["endpoints"] == expected, "parent endpoint checkpoint/training/fit identity differs")
        endpoint_count += len(expected)
    audit.require(endpoint_count == 6 and parent["analysis"]["complete_outcomes"] is True
                  and parent["presentations_total"] == 96000, "complete six-endpoint parent required")
    return dict(parent_matrix_proof=audit.proof(body), source_shards_verified=4, endpoints_verified=endpoint_count)


def window_metadata(manifest):
    ancestors, anchors, partitions = [], [], []
    for episode in manifest["episodes"]:
        n = episode["h6_windows"]
        ancestors.extend([episode["ancestor"]]*n)
        anchors.extend(range(0, n*6, 6))
        partitions.extend([episode["partition"]]*n)
    train = [i for i, part in enumerate(partitions) if part == "train"]
    diagnostic = [i for i, part in enumerate(partitions) if part == "validation"]
    audit.require((len(train), len(diagnostic)) == (945, 223), "historical window partition differs")
    order = np.asarray(train+diagnostic, dtype=np.int64)
    return order, np.asarray(ancestors), np.asarray(anchors, dtype=np.int64), np.asarray(partitions)


def summary(errors, ancestors):
    def stats(array):
        values = array.astype(np.float64).reshape(-1)
        return dict(scalar_xy_elements=len(values), absolute_xy_error_sum_mm=float(values.sum()),
                    physical_xy_mae_mm=float(values.mean()), p95_absolute_xy_error_mm=float(np.percentile(values, 95)))
    return dict(all=stats(errors),
                per_ancestor={str(root): stats(errors[ancestors == root]) for root in sorted(set(ancestors))},
                per_lane={str(lane): stats(errors[:, lane, :]) for lane in range(6)})


def audit_arrays(body, endpoint, row, manifest, statistics):
    order, ancestors, anchors, partitions = window_metadata(manifest)
    names = {"window_indices", "ancestor", "anchor", "partition", "normalized_predictions",
             "physical_predictions_m", "physical_labels_m", "signed_xy_error_m", "absolute_xy_error_mm"}
    with np.load(io.BytesIO(body), allow_pickle=False) as archive:
        audit.require(set(archive.files) == names, "NPZ array inventory differs")
        arrays = {key: archive[key] for key in names}
    for key, wanted in (("window_indices", order), ("ancestor", ancestors[order]),
                        ("anchor", anchors[order]), ("partition", partitions[order])):
        audit.require(np.array_equal(arrays[key], wanted), "NPZ window/ancestor/anchor/partition identity differs")
    audit.require(arrays["window_indices"].dtype == arrays["anchor"].dtype == np.int64,
                  "NPZ index dtype differs")
    for key in ("normalized_predictions", "physical_predictions_m", "physical_labels_m", "signed_xy_error_m"):
        value = arrays[key]
        audit.require(value.dtype == np.float32 and value.shape == (1168, 6, 2) and np.isfinite(value).all(),
                      f"NPZ shape/dtype/values differ: {key}")
    predicted, physical, labels = (arrays[key] for key in
                                  ("normalized_predictions", "physical_predictions_m", "physical_labels_m"))
    minimum = np.asarray(statistics["action"]["min"], dtype=np.float32)
    span = np.asarray(statistics["action"]["max"], dtype=np.float32)-minimum
    audit.require(np.array_equal(physical, (predicted+np.float32(1))/np.float32(2)*span+minimum),
                  "physical prediction normalization differs")
    signed = physical-labels
    errors = np.abs(signed).astype(np.float64)*1000
    audit.require(np.array_equal(signed, arrays["signed_xy_error_m"])
                  and arrays["absolute_xy_error_mm"].dtype == np.float64
                  and np.array_equal(errors, arrays["absolute_xy_error_mm"]), "raw residual arithmetic differs")
    restored_labels = labels[np.argsort(order)]
    offset = 0
    for episode in manifest["episodes"]:
        count = episode["h6_windows"]
        group = np.ascontiguousarray(restored_labels[offset:offset+count])
        audit.require(sha256(group.tobytes()).hexdigest() == episode["executed_h6_label_sha256"],
                      "physical labels differ from executed historical H6 labels")
        offset += count
    fit = endpoint["final_fit"]
    audit.require(row["final_fit_verified"] is True and no_elapsed(row["final_fit"]) == no_elapsed(fit),
                  "cloud exact-fit receipt differs from parent")
    for name, start, stop in (("train", 0, 945), ("validation", 945, 1168)):
        expected = fit["partitions"][name]
        audit.require(sha256(order[start:stop].tobytes()).hexdigest() == expected["indices_sha256"]
                      and sha256(np.ascontiguousarray(predicted[start:stop]).tobytes()).hexdigest()
                      == expected["normalized_predictions_sha256"], "partition prediction or indices digest differs")
        # Reproduce original per-batch float64 sums and its multiplication order.
        physical_sum = prediction_sum = 0.
        for offset in range(start, stop, 16):
            end = min(offset+16, stop)
            physical_sum += float(np.abs(signed[offset:end]).astype(np.float64).sum())*1000
            prediction_sum += float(predicted[offset:end].astype(np.float64).sum())
        audit.require(expected["windows"] == stop-start and expected["scalar_xy_elements"] == (stop-start)*12
                      and physical_sum == expected["physical_abs_xy_error_sum_mm"]
                      and physical_sum/((stop-start)*12) == expected["physical_xy_mae_mm"]
                      and prediction_sum == expected["normalized_prediction_sum"], "historical fit sum/MAE differs")
    observed = summary(errors, arrays["ancestor"])
    audit.require(observed == row["residuals"], "ancestor/lane residual summary differs")
    return observed


def notebook_proof(folder, compute, spec, stage):
    audit.verify_notebook_binding(folder, compute, spec, stage, None)
    pins = verify_embedded_sources(folder, spec)
    book = read(folder / "notebook.ipynb")
    code = "\n".join("".join(cell["source"]) for cell in book["cells"] if cell["cell_type"] == "code")
    tree = ast.parse(code)
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "cloud_job"]
    audit.require(len(functions) == 1 and sha256((ast.get_source_segment(code, functions[0])+"\n").encode()).hexdigest()
                  == spec["wrapper_sha256"], "embedded wrapper source differs")
    return pins


def interpret(rows):
    by_identity = {(row["seed"], row["arm"]): row for row in rows}
    comparisons = {}
    for seed, arm in sorted(by_identity):
        if arm == "FTE256":
            continue
        baseline = by_identity[seed, "FTE256"]["residuals"]
        candidate = by_identity[seed, arm]["residuals"]
        delta = {ancestor: value["physical_xy_mae_mm"]-baseline["per_ancestor"][ancestor]["physical_xy_mae_mm"]
                 for ancestor, value in candidate["per_ancestor"].items()}
        comparisons[f"{arm}__{seed}"] = dict(
            ancestor_mae_difference_mm=delta, ancestors_improved=sum(value < 0 for value in delta.values()),
            ancestors_worse=sum(value > 0 for value in delta.values()), ancestors_tied=sum(value == 0 for value in delta.values()),
            all_ancestors_improved=all(value < 0 for value in delta.values()),
            largest_improvements=sorted(delta, key=delta.get)[:5], largest_regressions=sorted(delta, key=delta.get, reverse=True)[:5])
    concentrations = {}
    for row in rows:
        residual = row["residuals"]
        ranked = sorted(residual["per_ancestor"], key=lambda root: residual["per_ancestor"][root]["absolute_xy_error_sum_mm"], reverse=True)
        total = residual["all"]["absolute_xy_error_sum_mm"]
        lane = residual["per_lane"]
        concentrations[row["id"]] = dict(
            top5_ancestor_by_total_error=ranked[:5],
            top5_error_share=sum(residual["per_ancestor"][root]["absolute_xy_error_sum_mm"] for root in ranked[:5])/total if total else None,
            top5_ancestor_by_mae=sorted(ranked, key=lambda root: residual["per_ancestor"][root]["physical_xy_mae_mm"], reverse=True)[:5],
            early_lanes_0_to_2_mae_mm=sum(lane[str(i)]["absolute_xy_error_sum_mm"] for i in range(3))/sum(lane[str(i)]["scalar_xy_elements"] for i in range(3)),
            late_lanes_3_to_5_mae_mm=sum(lane[str(i)]["absolute_xy_error_sum_mm"] for i in range(3,6))/sum(lane[str(i)]["scalar_xy_elements"] for i in range(3,6)))
    return dict(ancestor_concentration=concentrations, paired_historical_fit_comparisons=comparisons,
                limitation="Descriptive historical ancestor/H6-lane residuals only. No online coverage, contact, causal bottleneck or optimization-sufficiency conclusion.",
                smooth_l1_verification="Preserved exact cloud final_fit receipt and strict normalized prediction SHA; no CPU-tolerance replacement of GPU SmoothL1.")


def run(runtime, manifest_path, remote_dir):
    spec = read(runtime / "CONTRACT_FROZEN.json")
    identity = {key: value for key, value in spec.items() if key != "contract_id"}
    audit.require(sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == spec["contract_id"]
                  and spec["schema"] == "ab-b-historical-supervision-readout-frozen-v1" and spec["execution_enabled"] is True,
                  "frozen readout contract differs")
    parent_binding = check_parent(spec)
    manifest_body = manifest_path.read_bytes()
    audit.require(sha256(manifest_body).hexdigest() == spec["input_manifest_sha256"], "historical manifest differs")
    manifest = json.loads(manifest_body)
    stats_body = (manifest_path.parent / "ACTION_STATS.json").read_bytes()
    audit.require(audit.pinned(stats_body, manifest["action_stats"]), "training-only normalization differs")
    stage, = spec["shards"]
    folder = runtime / "shard_01"
    acceptance = read(folder / "ARCHIVE_ACCEPTANCE.json")
    receipt_body = (folder / "drive_relay/TRANSFER_RECEIPT.json").read_bytes()
    receipt = json.loads(receipt_body)
    body = (folder / "drive_relay/AB_B_B02A_RESULT.json").read_bytes()
    compact = json.loads(body)
    upload, compute, archive = acceptance["uploaded"], acceptance["compute"], compact["archive"]
    audit.require(acceptance["status"] == "B02A_SHARD_ARCHIVED" and acceptance["contract_id"] == compact["contract_id"] == spec["contract_id"]
                  and acceptance["shard"] == compact["shard"] == 1
                  and acceptance["provider_readback"] == "FULL_BYTE_SHA256_PASS"
                  and audit.pinned(receipt_body, acceptance["publication"]) and receipt["compute"] == compute
                  and receipt["uploaded"] == upload and receipt["status"] == upload["provider_readback"] == "FULL_BYTE_SHA256_PASS"
                  and audit.pinned(body, acceptance["compact_result"])
                  and all(upload[key] == archive[key] for key in ("bytes", "sha256"))
                  and PurePosixPath(upload["name"]).name == upload["name"] and "\\" not in upload["name"],
                  "accepted archive/compact/receipt identity differs")
    audit.require(compute["ref"] == spec["cloud_ref"] and compute["version"] == 1
                  and compute["provider_status"] == "COMPLETE" and compute["automatic_replay"] is False
                  and compute["run_id"] == f"ab-b-b02a-{spec['contract_id'][:12]}-s01", "provider Save identity differs")
    pins = notebook_proof(folder, compute, spec, stage)
    with subprocess.Popen(["rclone", "cat", "--contimeout", "15s", "--timeout", "60s", "--retries", "1",
                           f"{remote_dir.rstrip('/')}/{upload['name']}"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as process:
        try:
            members = audit.archive_members(process.stdout, archive, stage["archive_cap_bytes"])
            audit.require(process.wait() == 0, "Drive byte stream failed")
        finally:
            if process.poll() is None:
                process.kill()
    terminal = {key: value for key, value in compact.items() if key != "archive"}
    audit.require(json.loads(members["TERMINAL.json"]) == terminal, "archived terminal differs from compact")
    detail_pin = terminal["matrix_detail"]
    audit.require(detail_pin["path"] == "SHARD_RESULT.json" and audit.pinned(members["SHARD_RESULT.json"], detail_pin), "readout detail pin differs")
    detail = json.loads(members["SHARD_RESULT.json"])
    audit.require({key:value for key,value in terminal.items() if key not in ("elapsed_seconds", "matrix_detail")}
                  == {key:value for key,value in detail.items() if key != "elapsed_seconds"}, "readout detail and terminal differ")
    audit.require(terminal["status"] == "COMPLETE" and terminal["diagnostic_type"] == "historical_supervision_readout"
                  and terminal["failure"] is None and terminal["pending"] is None and terminal["automatic_replay"] is False
                  and terminal["unknown_endpoints"] == [] and terminal["episodes"] == terminal["samples"] == []
                  and terminal["counts"] == spec["limits"] and all(type(v) is int and v == 0 for v in terminal["counts"].values())
                  and 0 <= detail["elapsed_seconds"] <= terminal["elapsed_seconds"] <= stage["active_seconds"],
                  "readout completion, zero-science ledger or active budget differs")
    extracted = json.loads(members["FEATURE_EXTRACTION.json"])
    expected = spec["expected_feature_extraction"]
    audit.require(all(extracted[key] == value for key,value in expected.items() if key != "roots_anchors_sha256")
                  and sha256(json.dumps(list(zip(extracted["roots"], extracted["anchors"])), separators=(",", ":")).encode()).hexdigest()
                  == expected["roots_anchors_sha256"], "qualified historical feature receipt differs")
    order, ancestors, anchors, _ = window_metadata(manifest)
    audit.require(extracted["roots"] == ancestors.tolist() and extracted["anchors"] == anchors.tolist(), "feature metadata differs from manifest")
    planned = {endpoint["id"]: (source, endpoint) for source in spec["readout_sources"] for endpoint in source["endpoints"]}
    rows = terminal["endpoint_readouts"]
    audit.require(len(planned) == len(rows) == 6 and {row["id"] for row in rows} == set(planned), "six-endpoint roster differs")
    audit.require({name for name in members if name.endswith(".npz")} == {eid+"_RESIDUALS.npz" for eid in planned},
                  "unexpected raw-array endpoint inventory")
    audited = []
    for row in rows:
        source, endpoint = planned[row["id"]]
        audit.require(row["status"] == "COMPLETE" and row["arm"] == endpoint["arm"] and row["seed"] == endpoint["seed"]
                      and row["source_contract_id"] == source["source_contract_id"], "readout endpoint identity differs")
        raw_pin = row["raw_arrays"]
        name = endpoint["id"]+"_RESIDUALS.npz"
        audit.require(raw_pin["path"] == name and audit.pinned(members[name], raw_pin), "raw NPZ pin differs")
        residual = audit_arrays(members[name], endpoint, row, manifest, json.loads(stats_body))
        audited.append(dict(id=row["id"], arm=row["arm"], seed=row["seed"], source_contract_id=row["source_contract_id"],
                            raw_arrays=raw_pin, residuals=residual))
    return dict(status="HISTORICAL_SUPERVISION_READOUT_INDEPENDENT_PASS", contract_id=spec["contract_id"],
                contract_proof=audit.proof((runtime / "CONTRACT_FROZEN.json").read_bytes()),
                compact_proof=audit.proof(body), archive=audit.proof_summary(archive), drive_file_id=upload["file_id"],
                compute=compute, embedded_sources_sha256=pins, counts=terminal["counts"], elapsed_seconds=terminal["elapsed_seconds"],
                parent_matrix_proof=spec["parent_matrix_proof"], parent_binding=parent_binding, feature_identity=expected,
                endpoint_readouts=audited, interpretation=interpret(audited))


def fixtures():
    # Keep the fixture local and cheap: exact arithmetic and summaries only.
    errors = np.arange(36, dtype=np.float64).reshape(3,6,2)
    result = summary(errors, np.asarray(["a", "b", "a"]))
    assert result["all"]["scalar_xy_elements"] == 36
    assert result["per_ancestor"]["a"]["scalar_xy_elements"] == 24
    assert sum(row["absolute_xy_error_sum_mm"] for row in result["per_lane"].values()) == float(errors.sum())
    assert no_elapsed(dict(x=1, child=dict(elapsed_seconds=9, value="sha"))) == dict(x=1, child=dict(value="sha"))
    assert no_elapsed(dict(value=1.)) != no_elapsed(dict(value=1.0000000001))
    # Synthetic full 945/223 ABI verifies raw-label SHA and strict prediction SHA.
    manifest = dict(episodes=[dict(ancestor=root, partition=part, h6_windows=n,
                                  executed_h6_label_sha256=sha256(np.zeros((n,6,2),dtype=np.float32).tobytes()).hexdigest())
                              for root,part,n in (("a","train",945),("b","validation",223))])
    order, ancestors, anchors, parts = window_metadata(manifest)
    predicted = np.zeros((1168,6,2), dtype=np.float32)
    labels = np.zeros_like(predicted)
    physical = np.full_like(predicted, .5)
    signed = physical-labels
    arrays = dict(window_indices=order, ancestor=ancestors[order], anchor=anchors[order], partition=parts[order],
                  normalized_predictions=predicted, physical_predictions_m=physical, physical_labels_m=labels,
                  signed_xy_error_m=signed, absolute_xy_error_mm=np.abs(signed).astype(np.float64)*1000)
    fit = dict(partitions={})
    for name,start,stop in (("train",0,945),("validation",945,1168)):
        count = stop-start
        fit["partitions"][name] = dict(windows=count, scalar_xy_elements=count*12,
            indices_sha256=sha256(order[start:stop].tobytes()).hexdigest(),
            normalized_predictions_sha256=sha256(predicted[start:stop].tobytes()).hexdigest(),
            physical_abs_xy_error_sum_mm=float(count*12*500), physical_xy_mae_mm=500., normalized_prediction_sum=0.)
    endpoint = dict(final_fit=fit)
    row = dict(final_fit_verified=True, final_fit=fit, residuals=summary(arrays["absolute_xy_error_mm"], arrays["ancestor"]))
    statistics = dict(action=dict(min=[0.,0.], max=[1.,1.]))
    def encoded():
        stream = io.BytesIO()
        np.savez_compressed(stream, **arrays)
        return stream.getvalue()
    audit_arrays(encoded(), endpoint, row, manifest, statistics)
    # Change label and keep its dependent arithmetic self-consistent: manifest must reject it.
    labels[0,0,0] = .125
    arrays["signed_xy_error_m"] = physical-labels
    arrays["absolute_xy_error_mm"] = np.abs(arrays["signed_xy_error_m"]).astype(np.float64)*1000
    try:
        audit_arrays(encoded(), endpoint, row, manifest, statistics)
    except ValueError as error:
        assert "executed historical H6 labels" in str(error)
    else:
        raise AssertionError("tampered historical labels accepted")
    return "fixtures PASS"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("runtime", type=Path, nargs="?")
    cli.add_argument("manifest", type=Path, nargs="?")
    cli.add_argument("--remote-dir", default="gdrive:doastra-ab-b-20261110")
    cli.add_argument("--output", type=Path)
    cli.add_argument("--fixtures", action="store_true")
    args = cli.parse_args()
    if args.fixtures:
        print(fixtures())
    else:
        cli.error("runtime, manifest and --output required") if not (args.runtime and args.manifest and args.output) else None
        result = run(args.runtime, args.manifest, args.remote_dir)
        with args.output.open("x", encoding="utf8") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
