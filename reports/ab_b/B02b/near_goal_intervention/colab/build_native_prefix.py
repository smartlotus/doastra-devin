"""Assemble a prospective Colab parity job from the unchanged Kaggle notebooks."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import split_opposite as split


def build():
    partition = split.verify_partition()
    first, second = [split.load(i) for i in (1, 2)]
    source_path = split.folder(1) / "shard_01/notebook.ipynb"
    cell, = split.base.read(source_path)["cells"]
    tree = ast.parse("".join(cell["source"]))
    groups = []
    for loop in ast.walk(tree):
        if not isinstance(loop, ast.For) or not isinstance(loop.iter, ast.Call):
            continue
        call = loop.iter.func
        if not isinstance(call, ast.Attribute) or call.attr != "items" or not isinstance(call.value, ast.Dict):
            continue
        value = ast.literal_eval(call.value)
        if "a02_cloud_runtime.py" in value or split.WORKER in value:
            groups.append(value)
    setup, programs = groups
    job, = (node for node in ast.walk(tree) if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name) and node.func.id == "cloud_job")
    runtime = ast.literal_eval(job.args[0])
    worker = programs[split.WORKER]
    worker = split.opposite.replace_once(worker, "while env.current_step<1000:", "while controls < 6:")
    worker = split.opposite.replace_once(worker,
        "        require(status in ('SUCCESS','TIMEOUT','ACTION_OUT_OF_ENVELOPE'),'missing suffix outcome')",
        "        require(status == 'TECHNICAL_UNKNOWN' and controls == 6 and not queue, 'incomplete six-control prefix')\n"
        "        status = 'PREFIX_EXECUTED'")
    worker = split.opposite.replace_once(worker,
        "        valid = all(row['status'] in ('SUCCESS', 'TIMEOUT') for row in result['trials'])\n"
        "        successes = sum(row['status'] == 'SUCCESS' for row in result['trials'])\n"
        "        result.update(status='COMPLETE' if valid else 'INCOMPLETE',\n"
        "                      opposite_successes=successes if valid else None)",
        "        require(all(row['status'] == 'PREFIX_EXECUTED' for row in result['trials']), 'bad prefix terminal')\n"
        "        result['status'] = 'PREFIXES_EXECUTED_AWAITING_HASH_COMPARISON'")
    compile(worker, split.WORKER, "exec")
    programs = dict(programs, **{split.WORKER: worker})
    cases = first["cases"] + second["cases"]
    assert [row["id"] for row in cases] == partition["case_order"]
    limits = dict(first["limits"], controls=18, physics_steps=900, restores=3,
                  native_policy_queries=6, fte_queries=15)
    runtime.update(cases=cases, limits=limits, shards=[dict(first["shards"][0], limits=limits)],
                   schema="ab-b-colab-native-prefix-v1", decision_rule=None)
    runtime.pop("contract_id")
    pins = {key: sha256(text.encode()).hexdigest() for key, text in programs.items()}
    runtime["programs_sha256"] = pins
    expected = split.base.read(HERE.parent / "CPU_PREFIX_NATIVE_RESULT_001.json")
    prefixes = {row["case"]: row["controls"] for row in expected["trials"] if row["arm"] == "OPPOSITE_DELTA"}
    assert set(prefixes) == set(partition["case_order"]) and all(len(rows) == 6 for rows in prefixes.values())
    cut_audit = split.base.read(HERE.parent.parent / "near_goal_state_qualification/QUALIFICATION_AUDIT_001.json")
    cuts = {row["id"]: {key: row[key] for key in ("history_sha256", "integration_sha256")} for row in cut_audit["cases"]}
    body = dict(status="COLAB_PREFIX_ONLY_PACKAGE", originals=[first["contract_id"], second["contract_id"]],
                setup=setup, programs=programs, runtime=runtime, cpu_prefixes=prefixes, original_cuts=cuts)
    contract_id = sha256(json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    runtime["contract_id"] = contract_id
    return body


if __name__ == "__main__":
    work = split.WORK.with_name("near_goal_colab_native_prefix_001")
    work.mkdir(exist_ok=True)
    data = build()
    with (work / "NATIVE_PREFIX_PACKET_002.json").open("x", encoding="utf-8") as f:
        json.dump(data, f, allow_nan=False)
        f.write("\n")
    print(json.dumps(dict(contract_id=data["runtime"]["contract_id"], cases=len(data["runtime"]["cases"]),
                          limits=data["runtime"]["limits"], provider_calls=0)))
