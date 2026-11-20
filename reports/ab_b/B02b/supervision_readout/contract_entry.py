"""Freeze and run a separate zero-update historical residual readout.

Reuse the accepted private Save/Drive route, adding four version-pinned parent
notebook mounts. This contract cannot train or execute a native episode.
"""
import argparse
import ast
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import inspect
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[3]
ROOT = TASK.parents[1]
RUNTIME = ROOT / ".runtime/ab_b_local_20261110/supervision_readout_001"
PARENT = HERE.parent / "FULL_MATRIX_001.json"
sys.path[:0] = [str(ROOT), str(TASK / "research/ab_b"),
                str(ROOT / ".runtime/ops_ab_b/research/ab_b")]
import bottleneck_contract as base


def configure():
    proxy = os.environ.get("AB_B_KAGGLE_PROXY", "http://127.0.0.1:1089")
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "AB_B_DRIVE_PROXY"):
        os.environ.setdefault(name, proxy)
    base.configure("formal")
    base.transport.B02A = RUNTIME.relative_to(ROOT)
    base.transport.shard_ref = lambda spec, shard: spec["cloud_ref"]


def wrapper_source():
    source = inspect.getsource(base.cloud_job)
    replacements = {
        'formal_run = spec.get("schema") == "ab-b-bottleneck-formal-frozen-v1"': 'formal_run = True',
        "run_module('ab_b.bottleneck_cloud'": "run_module('ab_b.supervision_cloud'",
        "BOTTLENECK_FORMAL_INCOMPLETE": "SUPERVISION_READOUT_INCOMPLETE",
    }
    for old, new in replacements.items():
        if old not in source:
            raise ValueError("accepted wrapper template changed")
        source = source.replace(old, new)
    return source


def source_texts():
    return {name: path.read_text(encoding="utf8") for name, path in base.source_paths(ROOT).items()} | {
        "supervision_cloud.py": (HERE / "worker.py").read_text(encoding="utf8")}


def freeze():
    if RUNTIME.exists():
        raise RuntimeError("readout runtime exists; preserve and reconcile it")
    parent = base.read(PARENT)
    if not parent["analysis"]["complete_outcomes"] or parent["presentations_total"] != 96000:
        raise ValueError("accepted complete parent matrix required")
    old = base.read(ROOT / ".runtime/ab_b_local_20261110/bottleneck_remaining_visual_001/CONTRACT_FROZEN.json")
    keys = list(old)[:list(old).index("schema")]
    spec = {key: old[key] for key in keys}
    qualified = base.read(ROOT / ".runtime/ab_b_local_20261110/bottleneck_qualification_003/shard_01"
                          / "drive_relay/AB_B_B02A_RESULT.json")
    feature = qualified["feature_extraction"]
    expected = {key: feature[key] for key in ("tensor_shapes", "tensor_sha256", "train_windows",
                "diagnostic_windows", "learner_fields", "teacher_queries", "new_controls")}
    expected["roots_anchors_sha256"] = sha256(json.dumps(list(zip(feature["roots"], feature["anchors"])),
                                                          separators=(",", ":")).encode()).hexdigest()
    sources = []
    for shard in parent["matrix_shards"]:
        sources.append(dict(source_contract_id=shard["source_contract_id"], archive=shard["archive"],
                            endpoints=[{key: endpoint[key] for key in
                                        ("id", "arm", "seed", "training", "checkpoint", "final_fit", "frozen_fingerprint")}
                                       for endpoint in shard["endpoints"]]))
    # The first completed-group audit predates embedding provider metadata.
    # Its compute identity is taken from its original immutable acceptance.
    roster = [("bottleneck_formal_002", 1), ("bottleneck_remaining_seed_001", 1),
              ("bottleneck_remaining_seed_001", 2), ("bottleneck_remaining_visual_001", 3)]
    for source, (folder, shard_id) in zip(sources, roster):
        runtime = ROOT / ".runtime/ab_b_local_20261110" / folder
        accepted = base.read(runtime / f"shard_{shard_id:02d}/ARCHIVE_ACCEPTANCE.json")
        compact = base.read(runtime / f"shard_{shard_id:02d}/drive_relay/AB_B_B02A_RESULT.json")
        if (accepted["contract_id"] != source["source_contract_id"]
                or accepted["provider_readback"] != "FULL_BYTE_SHA256_PASS"
                or accepted["compact_result"] != base.proof(runtime / f"shard_{shard_id:02d}/drive_relay/AB_B_B02A_RESULT.json")
                or any(compact["archive"][key] != source["archive"][key] for key in ("bytes", "sha256"))):
            raise ValueError("original parent acceptance changed")
        source.update(kernel_source=accepted["compute"]["ref"] + "/1",
                      kernel_id=accepted["compute"]["kernel_id"], archive=compact["archive"])
    texts = source_texts()
    if {key: sha256(texts[key].encode()).hexdigest() for key in old["sources_sha256"]} != old["sources_sha256"]:
        raise ValueError("accepted scientific production source changed")
    counts = dict(controls=0, physics_steps=0, teacher_queries=0, teacher_nfe=0,
                  fte_queries=0, native_policy_queries=0, resets=0, optimizer_updates=0)
    spec.update(schema="ab-b-historical-supervision-readout-frozen-v1", execution_enabled=True,
                purpose="Locate historical residual concentration by ancestor and H6 lane; no dose or online-coverage claim",
                authorization_source="USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016",
                independent_budget="Separate <=900 active seconds; no charge against or reopening of closed B02b",
                compiled_utc=datetime.now(timezone.utc).isoformat(),
                cloud_ref="lotus30/doastra-ab-b-supervision-readout-20261112-001",
                B01_acceptance=old["B01_acceptance"], input_manifest_sha256=old["input_manifest_sha256"],
                parent_matrix_proof=base.proof(PARENT), expected_feature_extraction=expected,
                sources=[*base.SOURCES, base.INPUT], readout_sources=sources,
                kernel_sources=[source["kernel_source"] for source in sources],
                expected_endpoint_count=6, expected_windows_per_endpoint=1168, batch_size=16,
                limits=counts, shards=[dict(id=1, active_seconds=900, lease_seconds=960,
                                           archive_cap_bytes=8*1024**2, limits=counts)],
                sources_sha256={name: sha256(body.encode()).hexdigest() for name, body in texts.items()},
                wrapper_sha256=sha256(wrapper_source().encode()).hexdigest(),
                stop_conditions=["Any input/source/checkpoint/prediction mismatch", "STOP or absolute deadline",
                                 "Retain missing endpoint readouts; no replacement or automatic replay"],
                selection="All six accepted1000-update endpoints; all945/223 windows; no model selection")
    raw = json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()
    if len(raw) >= 48*1024:
        raise ValueError("readout spec exceeds existing private relay bound")
    spec["contract_id"] = sha256(raw).hexdigest()
    RUNTIME.mkdir()
    base.write(RUNTIME / "CONTRACT_FROZEN.json", spec)
    return dict(status="SUPERVISION_READOUT_FROZEN", contract_id=spec["contract_id"], compact_spec_bytes=len(raw))


def prepare(spec, *, folder=RUNTIME, module_texts=None, wrapper_text=None):
    texts = source_texts() if module_texts is None else module_texts
    if {name: sha256(body.encode()).hexdigest() for name, body in texts.items()} != spec["sources_sha256"]:
        raise ValueError("frozen readout source changed")
    wrapper = wrapper_source() if wrapper_text is None else wrapper_text
    if sha256(wrapper.encode()).hexdigest() != spec["wrapper_sha256"]:
        raise ValueError("frozen wrapper changed")
    book = base.read(ROOT / base.transport.B01 / "notebook.ipynb")
    tree = ast.parse("\n".join("".join(cell["source"]) for cell in book["cells"] if cell["cell_type"] == "code"))
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Name) and node.func.id == "cloud_body"]
    modules = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            try:
                value = ast.literal_eval(node)
            except (ValueError, TypeError):
                continue
            if set(value) == set(base.MODULES) and all(isinstance(v, str) for v in value.values()):
                modules.append(value)
    if len(calls) != 1 or len(modules) != 1:
        raise ValueError("accepted runtime template is ambiguous")
    runtime_spec = dict(spec, active_shard=1,
                        native_lock_function=ast.literal_eval(calls[0].args[0])["native_lock_function"],
                        latest_compute_start_utc=(datetime.now(timezone.utc)+timedelta(hours=3)).isoformat())
    code = ("from datetime import datetime, timezone\nimport hashlib,json,subprocess,sys,tempfile\nfrom pathlib import Path\n"
            + inspect.getsource(base.read) + "\n" + inspect.getsource(base.write) + "\n"
            + inspect.getsource(base.proof) + "\n" + wrapper + "\n"
            + "with tempfile.TemporaryDirectory(prefix='readout-code-') as temporary:\n"
            + "    source_root=Path(temporary)\n"
            + f"    for name, source in {modules[0]!r}.items():\n"
            + "        (source_root/name).write_text(source,encoding='utf8')\n"
            + "    (source_root/'ab_b').mkdir()\n"
            + f"    for name, source in {texts!r}.items():\n"
            + "        (source_root/'ab_b'/name).write_text(source,encoding='utf8')\n"
            + "    sys.path.insert(0,str(source_root))\n"
            + f"    cloud_job({runtime_spec!r})\n")
    compile(code, "supervision-readout-notebook", "exec")
    target = folder / "shard_01"
    target.mkdir(exist_ok=False)
    base.write(target / "notebook.ipynb", dict(nbformat=4, nbformat_minor=5, metadata=book["metadata"],
               cells=[dict(cell_type="code", id="historical-readout", execution_count=None,
                           outputs=[], metadata={}, source=code.splitlines(True))]))
    prepared = dict(contract_id=spec["contract_id"], shard=1, ref=spec["cloud_ref"], sources=spec["sources"],
                    kernel_sources=spec["kernel_sources"], notebook=base.proof(target / "notebook.ipynb"),
                    latest_compute_start_utc=runtime_spec["latest_compute_start_utc"], automatic_replay=False)
    base.write(target / "SHARD_PREPARED.json", prepared)
    return prepared


def submit(spec, *, folder=RUNTIME):
    from research.b1_remaining_kaggle_20261025.batch_bridge import targeted_absence
    from research.b1_remaining_kaggle_20261025.dataset_transport import metadata
    from research.b1_remaining_kaggle_20261025.reference_dispatch import single_save_transport
    from research.kaggle_adapter_20261024.account import authenticated_api, normalized_quota
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest, KernelExecutionType
    target = folder / "shard_01"
    prep = base.read(target / "SHARD_PREPARED.json")
    notebook = target / "notebook.ipynb"
    if (prep["notebook"] != base.proof(notebook) or prep["contract_id"] != spec["contract_id"]
            or prep["ref"] != spec["cloud_ref"] or prep["kernel_sources"] != spec["kernel_sources"]):
        raise ValueError("frozen readout preparation differs")
    if any(path.exists() for path in (ROOT / "STOP", folder / "STOP", target / "STOP", target / "SAVE_ATTEMPT.json")):
        raise RuntimeError("STOP or prior Save intent requires reconciliation")
    if datetime.now(timezone.utc) >= datetime.fromisoformat(prep["latest_compute_start_utc"]):
        raise RuntimeError("unsent preparation expired; preserve it")
    relay = base.transport.checked_relay(ROOT, spec, folder)
    base.transport.verify_refreshable_delivery(ROOT, relay)
    api = authenticated_api()
    for reference in spec["sources"]:
        slug, version = reference.rsplit("/", 1)
        if metadata(api, slug) != {"private": True, "version": int(version)}:
            raise ValueError("version-pinned private dataset changed")
    with api.build_kaggle_client() as client:
        quota = normalized_quota(client.kernels.kernels_api_client.get_accelerator_quota_statistics())["gpuQuota"]
    total, used, reserved = [float(quota[key].removesuffix("s")) for key in
                             ("totalTimeAllowed", "timeUsed", "timeReserved")]
    lease = spec["shards"][0]["lease_seconds"]
    if quota.get("isPayToScaleEnabled") is True or total-used-reserved < lease:
        raise RuntimeError("free GPU quota below the frozen lease")
    absent = targeted_absence(api, spec["cloud_ref"], {"ref": "lotus30/doastra-ab-b-so100-preflight-20261110-001"})
    base.write(target / "SAVE_ATTEMPT.json", dict(ref=spec["cloud_ref"], shard=1, contract_id=spec["contract_id"],
               quota=quota, notebook=prep["notebook"], kernel_sources=spec["kernel_sources"], absence=absent,
               at=datetime.now(timezone.utc).isoformat(), automatic_replay=False))
    request = ApiSaveKernelRequest()
    request.slug, request.new_title = spec["cloud_ref"], spec["cloud_ref"].split("/")[1]
    request.text = notebook.read_text(encoding="utf8")
    request.language, request.kernel_type, request.is_private = "python", "notebook", True
    request.enable_gpu, request.enable_tpu, request.enable_internet = True, False, False
    request.machine_shape, request.session_timeout_seconds = "NvidiaTeslaT4", lease
    request.dataset_data_sources, request.kernel_data_sources = spec["sources"], spec["kernel_sources"]
    request.kernel_execution_type = KernelExecutionType.SAVE_AND_RUN_ALL
    with api.build_kaggle_client() as client, single_save_transport(client):
        saved = client.kernels.kernels_api_client.save_kernel(request).to_dict()
    base.write(target / "SAVE_RESPONSE.json", saved)
    if saved["versionNumber"] != 1 or saved["ref"].removeprefix("/code/").lstrip("/") != spec["cloud_ref"]:
        raise ValueError("unexpected Save identity; reconcile the original intent")
    return {key: saved[key] for key in ("ref", "kernelId", "versionNumber")}


def operation(name):
    configure()
    if name == "freeze":
        return freeze()
    spec = base.read(RUNTIME / "CONTRACT_FROZEN.json")
    identity = {key:value for key,value in spec.items() if key != "contract_id"}
    if sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest() != spec["contract_id"]:
        raise ValueError("frozen readout digest differs")
    if name == "prepare":
        return prepare(spec)
    if name == "bind-relay":
        return base.transport.bind_relay(ROOT, spec, RUNTIME, "e74fae5602e6261253e4d8cd6471a60b20ebe5e9")
    relay = base.transport.relay_module(ROOT)
    with relay.writer(RUNTIME / "control_shard_01"):
        if name == "submit":
            return submit(spec)
        if name == "publish":
            return base.transport.publish_shard(ROOT, spec, 1, RUNTIME / "shard_01", True)
        return base.transport.observe_shard(ROOT, spec, 1, RUNTIME / "shard_01")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("freeze", "prepare", "bind-relay", "submit", "publish", "observe"))
    print(json.dumps(operation(parser.parse_args().operation), indent=2))
