"""Freeze one conditional, fixed 120-control teacher-prefix diagnostic."""
import argparse
import ast
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "native_calibration"))
import native_formal_entry as formal

ROOT, base = formal.ROOT, formal.base
OLD = ROOT / ".runtime/ab_b_local_20261110/student_state_001"
RUNTIME = OLD.parent / "long_block_correction_001"
FIRST = OLD.parent / "fixed_block_correction_001"
BEHAVIOR = OLD.parent / "native_behavior_cpu_001"
REF = "lotus30/doastra-ab-b-long-block-correction-20261114-001"
SCHEMA = "ab-b-long-block-correction-frozen-v1"
OLD_ID = "719a61bdda7e91cae410911e37113521b3cc3aaa5e31d23b6f394b37b90e2f30"
SLOTS = ("b02ag-r02", "b02ag-r19", "b02ag-r20", "b02ag-r21")
ENV_KEYS = ("teacher_manifest_sha256", "teacher_sha256", "environment_manifest_sha256",
            "native_environment", "native_packet", "mujoco_library_sha256", "heads_manifest_sha256",
            "so100_files", "head_files", "teacher_files", "encoder_tensor_sha256", "accelerator",
            "min_free_bytes", "fte_seed", "action_bounds_m", "B01_acceptance", "sources",
            "teacher_backend", "render_vendor")


def digest(source):
    return sha256(source.encode()).hexdigest()


def original():
    frozen_path = OLD / "CONTRACT_FROZEN.json"
    folder = OLD / "shard_01"
    paths = {"acceptance": folder / "ARCHIVE_ACCEPTANCE.json", "save": folder / "SAVE_RESPONSE.json",
             "compact": folder / "drive_relay/AB_B_B02A_RESULT.json", "frozen": frozen_path,
             "notebook": folder / "notebook.ipynb", "preparation": folder / "SHARD_PREPARED.json"}
    spec, accepted, saved, compact, prepared = [base.read(paths[k]) for k in
                                                ("frozen", "acceptance", "save", "compact", "preparation")]
    formal.checked(spec["contract_id"] == accepted["contract_id"] == compact["contract_id"] == OLD_ID
                   and sha256(formal.canonical({k:v for k,v in spec.items() if k != "contract_id"})).hexdigest() == OLD_ID
                   and saved["kernelId"] == accepted["compute"]["kernel_id"] == 144438237
                   and saved["versionNumber"] == accepted["compute"]["version"] == 1
                   and saved["ref"] == "/code/" + accepted["compute"]["ref"]
                   and accepted["compute"]["provider_status"] == "COMPLETE"
                   and accepted["provider_readback"] == "FULL_BYTE_SHA256_PASS"
                   and accepted["compact_result"] == base.proof(paths["compact"])
                   and accepted["publication"] == base.proof(folder/"drive_relay/TRANSFER_RECEIPT.json")
                   and prepared["notebook"] == base.proof(paths["notebook"])
                   and compact["failure"] is compact["pending"] is None,
                   "Original recovery source identity differs")
    archive = compact["archive"]
    formal.checked(archive["sha256"] == accepted["uploaded"]["sha256"] ==
                   "a84f1e04d1a1683a2ef72f1ce6e2d7263056505eb2362045f8864d2e4ad88e97"
                   and archive["bytes"] == accepted["uploaded"]["bytes"] == 25_047_040
                   and len(archive["members"]) == 15 and tuple(r["root_id"] for r in spec["roots"]) == SLOTS
                   and tuple(r["root_id"] for r in compact["episodes"]) == SLOTS
                   and [r["teacher_status"] for r in compact["episodes"]] == ["SUCCESS"]*3 + ["TIMEOUT"]
                   and all(r["fte_replay_status"] == "EXACT_ARCHIVED_REPLAY" and r["failure"] is r["pending"] is None
                           for r in compact["episodes"]), "Original four-cut evidence differs")
    source = dict(contract_id=OLD_ID, archive=archive, kernel_source=accepted["compute"]["ref"]+"/1",
                  source_pins={k:base.proof(p) for k,p in paths.items()})
    return spec, source, base.read(paths["notebook"]), compact


def template(book, old):
    text = "\n".join("".join(cell["source"]) for cell in book["cells"] if cell["cell_type"] == "code")
    tree = ast.parse(text)
    inherited, modules, launch = [], [], []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "cloud_job":
            launch.append(ast.literal_eval(node.args[0]))
        if isinstance(node, ast.For) and isinstance(node.iter, ast.Call) and isinstance(node.iter.func, ast.Attribute):
            if not isinstance(node.iter.func.value, ast.Dict):
                continue
            value = ast.literal_eval(node.iter.func.value)
            if set(value) == {"a02_cloud_native.py", "a02_cloud_runtime.py"}:
                inherited.append(value)
            elif set(value) == set(old["sources_sha256"]):
                modules.append(value)
    formal.checked(len(inherited) == len(modules) == len(launch) == 1
                   and all(launch[0][k] == v for k,v in old.items())
                   and {k:digest(v) for k,v in modules[0].items()} == old["sources_sha256"],
                   "Original saved runtime and module assembly differs")
    lines = text.splitlines(keepends=True)
    functions = {node.name:"".join(lines[node.lineno-1:node.end_lineno]).rstrip("\n")
                 for node in tree.body if isinstance(node,ast.FunctionDef)}
    formal.checked(set(functions) == {"read", "write", "proof", "cloud_job"}, "Original wrapper structure differs")
    return inherited[0], modules[0], launch[0]["native_lock_function"], functions


def wrapper(functions):
    source = functions["cloud_job"]
    before = "run_module('ab_b.b02a_worker'"
    formal.checked(source.count(before) == 1, "Original worker dispatch differs")
    source = source.replace(before, "run_module('ab_b.long_block_worker'")
    # The archived wrapper commits indented TERMINAL JSON, as required by the relay.
    before = '    result.update(failure=failure, elapsed_seconds=time.monotonic()-started)'
    formal.checked(source.count(before) == 1, "Original closeout differs")
    source = source.replace(before, '''    if failure is not None or not compact.exists():
        committed = result.get("correction_rows", [])
        if not committed:
            committed = [read(p) for p in sorted(out.glob("*_CORRECTION.json"))]
        planned = [root["root_id"] for root in spec["roots"]]
        indexed = {row["root_id"]:row for row in committed}
        result.update(status="INCOMPLETE", episodes=[], samples=[], correction_rows=[
            indexed.get(root, dict(root_id=root, status="TECHNICAL_UNKNOWN" if
                (out / f"{root}_CORRECTION_TRACE.jsonl").exists() or str(result.get("pending", "")).startswith(root+" ")
                else "NOT_RUN")) for root in planned])
    result.update(teacher_prefix_controls=spec["teacher_prefix_controls"],
                  failure=failure or result.get("failure"), elapsed_seconds=time.monotonic()-started)''')
    return source


def sources(old, book):
    inherited, modules, lock, functions = template(book, old)
    modules["fixed_block_worker.py"] = (HERE.parent/"fixed_block_correction/worker.py").read_text(encoding="utf8")
    modules["long_block_worker.py"] = (HERE/"worker.py").read_text(encoding="utf8")
    functions["cloud_job"] = wrapper(functions)
    return inherited, modules, lock, functions


def source_hashes(inherited, modules, lock, functions):
    return dict(runtime={k:digest(v) for k,v in inherited.items()},
                workers={k:digest(v) for k,v in modules.items()}, native_lock=digest(lock),
                wrapper={k:digest(v) for k,v in functions.items()})


def six_control_evidence():
    paths = {"audit":FIRST/"CORRECTION_AUDIT.json", "acceptance":FIRST/"shard_01/ARCHIVE_ACCEPTANCE.json",
             "compact":FIRST/"shard_01/drive_relay/AB_B_B02A_RESULT.json",
             "terminal_semantics":FIRST/"TERMINAL_SEMANTICS_AUDIT_001.json"}
    audit, accepted, compact = [base.read(paths[k]) for k in ("audit", "acceptance", "compact")]
    cid = "af32ef6ee06a7e7316617a64aff2d3203992a7d28ca1ecf67db7411d09e0b1c9"
    formal.checked(audit["contract_id"] == accepted["contract_id"] == compact["contract_id"] == cid
        and audit["status"] == "CORRECTION_ARCHIVE_AUDITED" and audit["decision"] == "LOCAL_EXAMPLE_ONLY"
        and audit["wins"] == 1 and audit["planned"] == 4
        and [row["root_id"] for row in audit["rows"]] == list(SLOTS)
        and [row["status"] for row in audit["rows"]] == ["TIMEOUT", "SUCCESS", "TIMEOUT", "TIMEOUT"]
        and compact["status"] == "COMPLETE" and compact["pending"] is compact["failure"] is None
        and accepted["provider_readback"] == "FULL_BYTE_SHA256_PASS"
        and accepted["compute"]["kernel_id"] == 144916685 and accepted["compute"]["version"] == 1
        and accepted["compact_result"] == base.proof(paths["compact"])
        and audit["counts"] == compact["counts"] and audit["rows"] == compact["correction_rows"]
        and accepted["uploaded"]["sha256"] == compact["archive"]["sha256"]
        and accepted["uploaded"]["bytes"] == compact["archive"]["bytes"],
        "Original six-control archive must pass its complete local-example audit before a new freeze")
    strict = base.read(paths["terminal_semantics"])
    formal.checked(strict["status"] == "STRICT_TERMINAL_SEMANTICS_PASS"
        and strict["contract_id"] == cid and strict["original_audit"] == base.proof(paths["audit"])
        and strict["archive_sha256"] == accepted["uploaded"]["sha256"]
        and strict["controls"] == compact["counts"]["controls"]
        and strict["fte_queries"] == compact["counts"]["fte_queries"],
        "Original actual truncation semantics must pass before a new freeze")
    return {k:base.proof(v) for k,v in paths.items()}


def freeze():
    formal.checked(not RUNTIME.exists() and not any(path.exists() for path in (ROOT/"STOP", OLD.parent/"STOP")),
                   "Existing run or STOP")
    six_control = six_control_evidence()
    old, recovery, book, compact = original()
    assets = sources(old, book)
    behavior_path = BEHAVIOR/"BEHAVIOR_AUDIT.json"
    native_path = formal.RUNTIME/"NATIVE_MATRIX.json"
    review_path = HERE.parent/"RECOVERY_SUPERVISION_ELIGIBILITY_001.md"
    formal.checked(base.read(behavior_path)["status"] == "NATIVE_BEHAVIOR_CPU_ARCHIVE_AUDIT_PASS"
                   and base.read(native_path)["analysis"]["decision"] == "NO_TWO_SEED_NATIVE_GAIN",
                   "Accepted native and behavior evidence required")
    rows = list(zip(old["roots"], compact["episodes"], strict=True))
    formal.checked(all(root["physical_root_sha256"] == row["physical_root_sha256"] for root,row in rows)
                   and len({r["physical_root_sha256"] for r,_ in rows}) == 4, "Original physical roster differs")
    limits = dict(controls=3016, physics_steps=150800, fte_queries=424, resets=4, restores=8,
                  teacher_queries=0, teacher_nfe=0, teacher_preparation_nfe=0, optimizer_updates=0)
    spec = {key:old[key] for key in ENV_KEYS}
    spec.update(schema=SCHEMA, mode="long_block_correction", teacher_prefix_controls=120, execution_enabled=True, cloud_ref=REF,
        compiled_utc=datetime.now(timezone.utc).isoformat(),
        authorization_source="USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016", roots=old["roots"],
        six_control_evidence=six_control, recovery_source=recovery, kernel_sources=[recovery["kernel_source"]],
        original_cells=[{k:row[k] for k in ("root_id", "cut_sha256", "cut_input_sha256", "trace_sha256",
                        "teacher_status", "teacher_last_control", "fte_replay_status")} for _,row in rows],
        evidence={"native":base.proof(native_path),"behavior":base.proof(behavior_path),"recovery_review":base.proof(review_path)},
        source_hashes=source_hashes(*assets), analysis_sha256=digest((HERE/"analyze.py").read_text(encoding="utf8")),
        plan_sha256=digest((HERE/"PLAN_001.md").read_text(encoding="utf8")),
        archive_name="AB_B_B02A_NATIVE.tar",result_name="AB_B_B02A_RESULT.json", absolute_last_control=1000,
        decision_rule=dict(all_four_required=True, retain_r19_and_rescue_r02_or_r20="LOCAL_LONG_PREFIX_SIGNAL",
                           otherwise="CLOSE_FIXED_PREFIX_RECIPE", unknown="INCONCLUSIVE"),
        shards=[dict(id=1, cloud_ref=REF, active_seconds=1600, lease_seconds=1700, archive_cap_bytes=16*1024**2, limits=limits)])
    body = formal.canonical(spec)
    formal.checked(len(body) < 48*1024, "Frozen correction contract exceeds relay scope")
    spec["contract_id"] = sha256(body).hexdigest()
    RUNTIME.mkdir()
    base.write(RUNTIME/"CONTRACT_FROZEN.json", spec)
    return {"contract_id":spec["contract_id"], "status":"FROZEN_NOT_SUBMITTED", "bytes":len(body)}


def loaded():
    spec = base.read(RUNTIME/"CONTRACT_FROZEN.json")
    old, recovery, book, _ = original()
    assets = sources(old, book)
    formal.checked(spec["schema"] == SCHEMA and spec["cloud_ref"] == REF
                   and spec["recovery_source"] == recovery
                   and spec["six_control_evidence"] == six_control_evidence()
                   and spec["teacher_prefix_controls"] == 120
                   and spec["source_hashes"] == source_hashes(*assets)
                   and spec["analysis_sha256"] == digest((HERE/"analyze.py").read_text(encoding="utf8"))
                   and spec["plan_sha256"] == digest((HERE/"PLAN_001.md").read_text(encoding="utf8"))
                   and sha256(formal.canonical({k:v for k,v in spec.items() if k!="contract_id"})).hexdigest() == spec["contract_id"],
                   "Frozen 120-control sources or prerequisite evidence differs")
    return spec, assets


def prepare(spec, assets):
    inherited, modules, lock, functions = assets
    latest = (datetime.now(timezone.utc)+timedelta(hours=3)).isoformat()
    runtime = dict(spec, native_lock_function=lock, latest_compute_start_utc=latest)
    code = ("from datetime import datetime, timezone\nimport hashlib,json,subprocess,sys,tempfile\nfrom pathlib import Path\n"
            + "\n\n".join(functions.values()) + "\nwith tempfile.TemporaryDirectory(prefix='ab-b-long-block-') as tmp:\n"
            + "    source_root = Path(tmp)\n"
            + f"    for name, source in {inherited!r}.items():\n"
            + "        (source_root/name).write_text(source, encoding='utf8')\n    (source_root/'ab_b').mkdir()\n"
            + f"    for name, source in {modules!r}.items():\n"
            + "        (source_root/'ab_b'/name).write_text(source, encoding='utf8')\n    sys.path.insert(0, str(source_root))\n"
            + f"    cloud_job({runtime!r}, 1)\n")
    compile(code, "long-block-correction", "exec")
    target = RUNTIME/"shard_01"
    target.mkdir()
    notebook = target/"notebook.ipynb"
    base.write(notebook, dict(nbformat=4, nbformat_minor=5, metadata={"kernelspec":{
        "display_name":"Python 3", "language":"python", "name":"python3"}},
        cells=[dict(cell_type="code", id="ab-b-long-block", execution_count=None, metadata={}, outputs=[], source=code.splitlines(True))]))
    prepared = dict(contract_id=spec["contract_id"],shard=1,ref=REF,sources=spec["sources"],
        kernel_sources=spec["kernel_sources"],notebook=base.proof(notebook),latest_compute_start_utc=latest,
        prefix=formal.accepted_prefix(spec,1,RUNTIME),automatic_replay=False)
    base.write(target/"SHARD_PREPARED.json", prepared)
    return prepared


def operation(name):
    formal.configure()
    base.transport.B02A = RUNTIME.relative_to(ROOT)
    if name == "freeze":
        return freeze()
    spec, assets = loaded()
    if name == "prepare":
        return prepare(spec, assets)
    if name == "bind-relay":
        return base.transport.bind_relay(ROOT,spec,RUNTIME,"e74fae5602e6261253e4d8cd6471a60b20ebe5e9")
    folder = RUNTIME/"shard_01"
    relay = base.transport.relay_module(ROOT)
    with relay.writer(RUNTIME/"control_shard_01"):
        if name == "submit":
            formal.checked(not (RUNTIME.parent/"STOP").exists(), "AB-B parent STOP")
            return formal.submit(spec,1,RUNTIME)
        if name == "publish":
            return base.transport.publish_shard(ROOT,spec,1,folder,True)
        if (folder/"drive_relay/TRANSFER_ATTEMPT.json").exists():
            return base.transport.observe_shard(ROOT,spec,1,folder)
        sys.path.insert(0,str(HERE.parent))
        import watch_formal
        return watch_formal.read_once(folder)


if __name__ == "__main__":
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation",choices=("freeze","prepare","bind-relay","submit","publish","observe"))
    print(json.dumps(operation(parser.parse_args().operation),indent=2))
