"""Full-byte native shard audit and the prespecified24-cell paired decision."""
import argparse
import ast
from collections import Counter
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path

import numpy as np

import analyze_native as core

require, read, audit = core.require, core.read, core.audit


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def load(runtime):
    spec = read(runtime/"CONTRACT_FROZEN.json")
    core.frozen_digest(spec)
    pin = spec["models_manifest_ref"]
    body = (runtime/pin["path"]).read_bytes()
    manifest = json.loads(body)
    require(audit.pinned(body,pin) and canonical(manifest) == body,"full model manifest reference differs")
    here = Path(__file__).resolve().parent
    require(all(sha256((here/name).read_text(encoding="utf8").encode()).hexdigest() == value
                for name,value in spec["analysis_sources_sha256"].items()),"frozen analysis source changed")
    qbody = (here/"FROZEN_001.json").read_bytes()
    qualified = json.loads(qbody)
    q_audit = (here/"QUALIFICATION_AUDIT_001.json").read_bytes()
    require(audit.pinned(qbody,spec["qualification"]["frozen"])
            and audit.pinned(q_audit,spec["qualification"]["audit"])
            and qualified["models_manifest"] == manifest
            and {k:v for k,v in spec["sources_sha256"].items() if k != "native_models.py"} == qualified["sources_sha256"],
            "formal endpoints or qualified source identity differs")
    if "supersedes_unsent" in spec:
        require(spec["qualified_wrapper_sha256"] == qualified["wrapper_sha256"]
                and spec["packaging_revision"] == "FallbackgzipTRACEandPHYSICS;verifyexistinggzipagainstraw;preservepartialgzip;model/native/observercodesunchanged",
                "explicit packaging-only revision scope differs")
    else:
        require(spec["wrapper_sha256"] == qualified["wrapper_sha256"],"original qualified wrapper differs")
    return spec,manifest


def prefix_proofs(runtime,spec,shard):
    rows,physical = [],None
    for i in range(1,shard):
        target = runtime/f"shard_{i:02d}"
        paths = [target/p for p in ("drive_relay/AB_B_B02A_RESULT.json","ARCHIVE_ACCEPTANCE.json","NATIVE_AUDIT.json")]
        compact,accepted,checked = [read(p) for p in paths]
        saved = read(target/"SAVE_RESPONSE.json")
        compute = accepted["compute"]
        require(compute == checked["compute"] and compute["ref"] == spec["shards"][i-1]["cloud_ref"]
                and compute["kernel_id"] == saved["kernelId"] and compute["version"] == saved["versionNumber"] == 1
                and saved["ref"] == "/code/"+compute["ref"] and compute["provider_status"] == "COMPLETE"
                and compute["run_id"] == f"ab-b-b02a-{spec['contract_id'][:12]}-s{i:02d}"
                and checked["contract_proof"] == audit.proof((runtime/"CONTRACT_FROZEN.json").read_bytes())
                and checked["endpoint"] == spec["endpoints"][i-1],"prior actual Save/model/frozen proof differs")
        require(compact["contract_id"] == accepted["contract_id"] == checked["contract_id"] == spec["contract_id"]
                and compact["shard"] == accepted["shard"] == checked["shard"] == i
                and compact["status"] == "COMPLETE" and compact["pending"] is compact["failure"] is None
                and checked["status"] == "NATIVE_FORMAL_SHARD_ARCHIVE_PASS"
                and accepted["provider_readback"] == "FULL_BYTE_SHA256_PASS"
                and accepted["compact_result"] == checked["compact_proof"] == audit.proof(paths[0].read_bytes())
                and checked["acceptance_proof"] == audit.proof(paths[1].read_bytes()),"prior genuine same-contract archive/audit differs")
        actual = compact["physical_roots"]
        require(len(actual) == len(set(actual.values())) == 6
                and set(actual) == {r["id"] for r in spec["evaluation_roots"]}
                and actual == checked["physical_roots"] and (physical is None or physical == actual)
                and compact["counts"] == checked["counts"] and compact["evaluations_count"] == checked["observed_cells"] == 6
                and all(compact["archive"][k] == accepted["uploaded"][k] == checked["archive"][k] for k in ("bytes","sha256")),
                "prior real six-root pairing or archive differs")
        physical = actual
        rows.append(dict(shard=i,compact=audit.proof(paths[0].read_bytes()),acceptance=audit.proof(paths[1].read_bytes()),audit=audit.proof(paths[2].read_bytes())))
    return dict(expected_paired_roots=physical or {},prior_shards=rows)


def notebook_checker(runtime,manifest):
    def check(folder,compute,spec,stage):
        body = (folder/"notebook.ipynb").read_bytes()
        prepared = read(folder/"SHARD_PREPARED.json")
        transfer = read(folder/"drive_relay/TRANSFER_ATTEMPT.json")
        require(audit.pinned(body,prepared["notebook"])
                and transfer["notebook_sha256"] == prepared["notebook"]["sha256"] and transfer["compute"] == compute,
                "actual prepared notebook/provider transfer differs")
        book = json.loads(body)
        code = "\n".join("".join(c["source"]) for c in book["cells"] if c["cell_type"] == "code")
        tree = ast.parse(code)
        calls = [n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id == "cloud_job"]
        require(len(calls) == 1,"formal cloud entry ambiguous")
        actual = ast.literal_eval(calls[0].args[0])
        prefix = prefix_proofs(runtime,spec,stage["id"])
        require(all(actual[k] == v for k,v in spec.items()) and actual["active_shard"] == stage["id"]
                and actual["models_manifest"] == manifest and all(actual[k] == v for k,v in prefix.items())
                and prepared["prefix"] == prefix,"actual frozen model or same-contract prefix binding differs")
        template = spec["qualified_runtime_template"]
        require(sha256(actual["native_lock_function"].encode()).hexdigest() == template["native_lock_function_sha256"],
                "qualified runtime lock function differs")
        pins = core.readout.verify_embedded_sources(folder,spec)
        wrapper = [n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name == "cloud_job"]
        require(len(wrapper) == 1 and sha256((ast.get_source_segment(code,wrapper[0])+"\n").encode()).hexdigest() == spec["wrapper_sha256"],
                "actual frozen wrapper source differs")
        embedded,runtime_sources = [],[]
        for node in ast.walk(tree):
            if isinstance(node,ast.Dict):
                try:
                    value = ast.literal_eval(node)
                except (ValueError,TypeError):
                    continue
                if (set(value) == set(pins) and all(isinstance(v,str) for v in value.values())
                        and {k:sha256(v.encode()).hexdigest() for k,v in value.items()} == pins):
                    embedded.append(value)
                if (set(value) == set(template["modules_sha256"]) and all(isinstance(v,str) for v in value.values())
                        and {k:sha256(v.encode()).hexdigest() for k,v in value.items()} == template["modules_sha256"]):
                    runtime_sources.append(value)
        require(len(embedded) == 1,"formal scientific source dictionary ambiguous")
        require(len(runtime_sources) == 1,"qualified environment/setup source differs")
        model_tree = ast.parse(embedded[0]["native_models.py"])
        require(len(model_tree.body) == 1 and isinstance(model_tree.body[0],ast.Assign)
                and ast.literal_eval(model_tree.body[0].value) == manifest,"pinned model source constant differs")
        return pins
    return check


def historical_indices(manifest):
    parts = [r["partition"] for r in manifest["episodes"] for _ in range(r["h6_windows"])]
    result = {p:np.asarray([i for i,v in enumerate(parts) if v == p],dtype=np.int64) for p in ("train","validation")}
    require([len(result[k]) for k in ("train","validation")] == [945,223],"full945/223 partition required")
    return result


def shard_data(spec,stage,compact,members,manifest,historical,prefix):
    import torch
    require(compact["status"] == "COMPLETE" and compact["failure"] is compact["pending"] is None
            and compact["contract_id"] == spec["contract_id"] and compact["shard"] == stage["id"]
            and 0 <= compact["elapsed_seconds"] <= stage["active_seconds"],"formal shard incomplete or over active cap")
    detail_pin = compact["matrix_detail"]
    require(detail_pin["path"] == "SHARD_RESULT.json" and audit.pinned(members[detail_pin["path"]],detail_pin),"actual matrix detail differs")
    detail = json.loads(members[detail_pin["path"]])
    for key in ("contract_id","shard","mode","status","counts","pending","failure","models","fits","parities","physical_roots"):
        require(detail[key] == compact[key],"actual compact/detail differs: "+key)
    require(detail["mode"] == "formal" and detail["sentinels"] == detail["prefixes"] == [],"formal scope differs")
    eid, = stage["endpoint_ids"]
    planned = {m["id"]:m for source in manifest["sources"] for m in source["models"]}
    model = planned[eid]
    require(len(compact["models"]) == len(compact["fits"]) == len(compact["parities"]) == 1,"one loaded endpoint per formal shard required")
    loaded, = compact["models"]
    require(loaded["endpoint_id"] == eid and loaded["checkpoint_schema"] == model["checkpoint_schema"]
            and loaded["binding"] == model["expected_binding"] and loaded["frozen_fingerprint"] == model["frozen_fingerprint"]
            and loaded["optimizer_updates"] == 0,"fixed loaded model receipt differs")
    body = members[loaded["checkpoint"]["path"]]
    require(audit.pinned(body,loaded["checkpoint"]) and audit.pinned(body,model["checkpoint"]),"retained fixed input checkpoint bytes differ")
    payload = torch.load(io.BytesIO(body),map_location="cpu",weights_only=False)
    require(payload["binding"] == model["expected_binding"] and payload["schema"] == model["checkpoint_schema"]
            and payload["frozen_fingerprint"] == model["frozen_fingerprint"],"actual fixed endpoint payload differs")
    fit, = compact["fits"]
    audit.check_fit(fit["fit"],historical_indices(historical))
    require(fit["endpoint_id"] == eid and core.readout.no_elapsed(fit["fit"]) == core.readout.no_elapsed(model["final_fit"]),
            "fixed full historical prediction identity differs")
    parity, = compact["parities"]
    require(parity["endpoint_id"] == eid and parity["batch_size"] == 1 and parity["source"] == "historical_frames"
            and audit.is_hash(parity["cached_action_sha256"]) and parity["cached_action_sha256"] == parity["serving_action_sha256"]
            and parity["max_abs_action_difference_m"] == 0.,"fixed batch1 image/joint parity differs")
    extracted = json.loads(members["FEATURE_EXTRACTION.json"])
    expected = spec["expected_feature_extraction"]
    require(all(extracted[k] == expected[k] for k in ("tensor_shapes","tensor_sha256","train_windows","diagnostic_windows",
                "learner_fields","teacher_queries","new_controls"))
            and sha256(json.dumps(list(zip(extracted["roots"],extracted["anchors"])),separators=(",",":")).encode()).hexdigest()
            == expected["roots_anchors_sha256"],"formal historical feature identity differs")
    rows = detail["evaluations"]
    require(compact["evaluations_count"] == len(rows) == 6 and {r["evaluation_root_id"] for r in rows} == {r["id"] for r in spec["evaluation_roots"]}
            and all(r["endpoint_id"] == eid for r in rows),"all six planned formal cells required")
    root_summary = core.verify_physical_roots(detail["physical_roots"],spec["evaluation_roots"],spec["forbidden_reset_sha256"],
                                              rows,prefix["expected_paired_roots"] or None)
    mapping = json.loads(members["PHYSICS_MODEL_MAP.json"])
    verified = []
    for row in rows:
        summary = core.episode_trace(members,row,spec["action_bounds_m"],1000)
        physical, observations = core.physical_stream(members,row["observer"],mapping,row["controls"])
        trace = [json.loads(line) for line in gzip.decompress(members[row["trace_file"]]).splitlines()]
        states = [r for r in trace if r["kind"] in ("reset","control")]
        require(len(states) == len(observations) and all(s["integration_sha256"] == p["after_state_sha256"]
                for s,p in zip(states,observations)),"formal raw physical/trace state links differ")
        attempts = row["attempts"]
        require(attempts["resets"] == 1 and attempts["controls"] == row["controls"] and attempts["fte_queries"] == row["queries"]
                and attempts["native_policy_queries"] == row["queries"],"formal actual native reservation counts differ")
        verified.append(dict(summary,endpoint_id=eid,evaluation_root_id=row["evaluation_root_id"],reset_seed=row["reset_seed"],
                             physical=physical,attempts=attempts))
    ledger = core.bounded_ledger(compact["counts"],stage["limits"],json.loads(members["LEDGER.json"]),spec["contract_id"],rows)
    require(ledger["unallocated_reservations"] == {k:1 if k == "fte_queries" else 0 for k in core.COUNT_KEYS}
            and compact["counts"]["fte_queries"] == compact["counts"]["native_policy_queries"]+1,
            "one historical parity call and all native operations must reconcile")
    return dict(status="NATIVE_FORMAL_SHARD_ARCHIVE_PASS",contract_id=spec["contract_id"],shard=stage["id"],
                endpoint={k:model[k] for k in ("id","arm","seed","role")},planned_cells=6,observed_cells=6,
                counts=compact["counts"],elapsed_seconds=compact["elapsed_seconds"],physical_roots=detail["physical_roots"],
                root_checks=root_summary,rows=verified,limits=stage["limits"],prefix=prefix,
                limitation="Fixed combined-dose/rate development screen; six shared physical units; no new training, pureLR causal effect or independent confirmation.")


def run(runtime,shard,manifest_path,remote_dir):
    spec,manifest = load(runtime)
    stage = spec["shards"][shard-1]
    body = manifest_path.read_bytes()
    require(sha256(body).hexdigest() == spec["input_manifest_sha256"],"actual historical input manifest differs")
    prefix = prefix_proofs(runtime,spec,shard)
    compact,members,proofs = core.accepted_archive(runtime,spec,stage,remote_dir,notebook_checker(runtime,manifest))
    checked = shard_data(spec,stage,compact,members,manifest,json.loads(body),prefix)
    accepted = runtime/f"shard_{shard:02d}/ARCHIVE_ACCEPTANCE.json"
    return dict(checked,archive=proofs["archive"],drive_file_id=proofs["drive_file_id"],compute=proofs["compute"],
                compact_proof=proofs["compact_proof"],acceptance_proof=audit.proof(accepted.read_bytes()),
                contract_proof=audit.proof((runtime/"CONTRACT_FROZEN.json").read_bytes()))


def aggregate(runtime):
    spec,manifest = load(runtime)
    require(spec["decision_rule"] == dict(each_seed_gain="strictly positive full-denominator lower bound", candidate_floor_successes=3,
        candidate_floor_denominator=6, positive="NATIVE_CALIBRATION_DEVELOPMENT_GAIN", gain_below_floor="LOCAL_GAIN_BELOW_BASELINE_FLOOR",
        negative="NO_TWO_SEED_NATIVE_GAIN", unresolved="INCOMPLETE_OR_INELIGIBLE", physical_units=6, seed_weights=[.5,.5]),
        "native matrix decision differs from the predeclared rule")
    model_rows = [dict(id=e["id"],seed=e["seed"],variant="parent" if e["role"] == "parent" else "lower_rate") for e in spec["endpoints"]]
    rows,stages,counts = [],[],Counter()
    physical = None
    for i in range(1,5):
        folder = runtime/f"shard_{i:02d}"
        checked = read(folder/"NATIVE_AUDIT.json")
        compact = folder/"drive_relay/AB_B_B02A_RESULT.json"
        accepted = folder/"ARCHIVE_ACCEPTANCE.json"
        require(checked["status"] == "NATIVE_FORMAL_SHARD_ARCHIVE_PASS" and checked["contract_id"] == spec["contract_id"]
                and checked["shard"] == i and checked["compact_proof"] == audit.proof(compact.read_bytes())
                and checked["acceptance_proof"] == audit.proof(accepted.read_bytes())
                and checked["prefix"] == prefix_proofs(runtime,spec,i),"actual audited matrix prefix changed")
        require(physical is None or physical == checked["physical_roots"],"four endpoints do not share the same six physical roots")
        physical = checked["physical_roots"]
        rows.extend(checked["rows"])
        counts.update(checked["counts"])
        stages.append(dict(shard=i,audit_proof=audit.proof((folder/"NATIVE_AUDIT.json").read_bytes()),
                           archive=checked["archive"],drive_file_id=checked["drive_file_id"],elapsed_seconds=checked["elapsed_seconds"]))
    require(all(counts[k] <= spec["limits"][k] for k in counts) and counts["optimizer_updates"] == counts["teacher_queries"] == 0,
            "complete matrix exceeds its frozen scope")
    return dict(contract_id=spec["contract_id"],status="NATIVE_CALIBRATION_MATRIX_RECONCILED",counts=dict(counts),
                analysis=core.paired_gate(model_rows,spec["evaluation_roots"],rows),physical_roots=physical,rows=rows,shards=stages,
                elapsed_seconds=sum(s["elapsed_seconds"] for s in stages))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation",choices=("shard","aggregate"))
    parser.add_argument("runtime",type=Path)
    parser.add_argument("--shard",type=int,choices=range(1,5),default=1)
    parser.add_argument("--manifest",type=Path)
    parser.add_argument("--remote-dir",default="gdrive:doastra-ab-b-20261110")
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    result = aggregate(args.runtime) if args.operation == "aggregate" else run(args.runtime,args.shard,args.manifest,args.remote_dir)
    with args.output.open("x",encoding="utf8") as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write("\n")
    print(json.dumps(dict(status=result["status"],contract_id=result["contract_id"])),flush=True)
