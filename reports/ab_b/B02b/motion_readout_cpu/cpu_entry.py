"""Root-owned zero-GPU historical action-motion audit."""
import argparse
from datetime import datetime,timedelta,timezone
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"supervision_readout"))
import contract_entry as launcher

ROOT,TASK,base = launcher.ROOT,launcher.TASK,launcher.base
RUNTIME = ROOT/".runtime/ab_b_local_20261110/motion_readout_cpu_002"
PRIOR = ROOT/".runtime/ab_b_local_20261110/motion_readout_cpu_001"


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def configure():
    launcher.configure()
    base.transport.B02A = RUNTIME.relative_to(ROOT)


def source_bindings():
    sources = []
    for folder,label in (("learning_rate_probe_001","lr"),("dose_probe_001","constant")):
        runtime = ROOT/".runtime/ab_b_local_20261110"/folder
        accepted_path = runtime/"shard_01/ARCHIVE_ACCEPTANCE.json"
        compact_path = runtime/"shard_01/drive_relay/AB_B_B02A_RESULT.json"
        frozen_path = runtime/"CONTRACT_FROZEN.json"
        accepted,compact,frozen = [base.read(p) for p in (accepted_path,compact_path,frozen_path)]
        if (accepted["contract_id"] != compact["contract_id"] or frozen["contract_id"] != compact["contract_id"]
                or compact["status"] != "COMPLETE" or compact["failure"] is not None or compact["pending"] is not None
                or accepted["provider_readback"] != "FULL_BYTE_SHA256_PASS" or accepted["compact_result"] != base.proof(compact_path)
                or any(compact["archive"][k] != accepted["uploaded"][k] for k in ("bytes","sha256"))):
            raise ValueError("actual accepted historical prediction archive differs")
        readouts = []
        for row in compact["endpoint_doses"]:
            selected = (1000,1500) if label == "lr" else (1500,)
            for point in row["dose_points"]:
                if point["cumulative_updates"] not in selected:
                    continue
                recipe = "parent1000" if point["cumulative_updates"] == 1000 else "lower_rate1500" if label == "lr" else "constant1500"
                readouts.append(dict(id=row["id"]+"-"+recipe,seed=row["seed"],recipe=recipe,raw_arrays=point["raw_arrays"],fit=point["fit"]))
        sources.append(dict(source_contract_id=compact["contract_id"],archive=compact["archive"],readouts=readouts,
            kernel_source=accepted["compute"]["ref"]+"/1",frozen=base.proof(frozen_path),acceptance=base.proof(accepted_path),compact=base.proof(compact_path)))
    return sources


def freeze():
    if RUNTIME.exists() or (ROOT/"STOP").exists():
        raise RuntimeError("preserve existing CPU runtime or STOP")
    sources = source_bindings()
    parent = base.read(ROOT/".runtime/ab_b_local_20261110/learning_rate_probe_001/CONTRACT_FROZEN.json")
    worker = (HERE/"worker.py").read_text(encoding="utf8")
    spec = dict(schema="ab-b-action-motion-cpu-frozen-v1",execution_enabled=True,
        authorization_source="USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016; user explicitly directed KaggleCPU continuation in current chat 2026-11-12",
        question="Is the fixed lower-rate historical-fit improvement distributed across small and large within-H6 action-label excursions?",
        scope="Allsixfixed parent1000/constant1500/lower_rate1500 archived readouts, both originalseeds,945train/223diagnostic windows;0newmodel/data/nativeexecution",
        cloud_ref="lotus30/doastra-ab-b-motion-readout-cpu-20261113-002",compiled_utc=datetime.now(timezone.utc).isoformat(),
        prior_failed_attempt=dict(contract=base.proof(PRIOR/"CONTRACT_FROZEN.json"),saved=base.proof(PRIOR/"shard_01/SAVE_RESPONSE.json"),
            kernel_id=144719037,version=1,provider_status="ERROR",reconciliation=base.proof(PRIOR/"FAILURE_RECONCILIATION.json"),
            cause="Missingkernelspecmetadata;papermillrefusedbeforecell;0sciencecalls;originalemptyoutputpreserved",
            lease_seconds_upper_bound=1200,repair_scope="Newexplicitattempt;onlynotebookmetadatarepair;unchangedscientificinput/control/readouts/workcaps"),
        sources=[base.INPUT],kernel_sources=[s["kernel_source"] for s in sources],prediction_sources=sources,
        input_manifest_sha256=parent["input_manifest_sha256"],B01_acceptance=parent["B01_acceptance"],
        stratification=dict(metric="max_l2_distance_to_lane0_within_H6_in_mm",arithmetic="float64 on originalfloat32labels",
            bins=["<=2mm",">2mm and <=10mm",">10mm"],selection="fixed before reading the stratified results; no threshold search or endpoint selection"),
        baseline=dict(recipe="repeat action_xy[anchor-1] acrosssixlanes",missing="All28anchor0windows explicitly unavailable; no zero-target imputation in baseline statistics",
            limitation="Previous teacher target is a teacher-forced descriptive comparator, not an admitted deployment policy"),
        scientific_limits="Historical descriptive analysis only; does not alter frozen24nativecells or establish coverage, native gain, independent confirmation or method novelty",
        enable_gpu=False,enable_tpu=False,enable_internet=False,model_forward_calls=0,
        sources_sha256={"worker.py":sha256(worker.encode()).hexdigest()},
        limits=dict(controls=0,physics_steps=0,teacher_queries=0,teacher_nfe=0,fte_queries=0,resets=0,optimizer_updates=0),
        shards=[dict(id=1,active_seconds=900,lease_seconds=1200,archive_cap_bytes=4*1024**2)],
        stop_conditions=["Input/archive/prediction/label mismatch","STOP or900active-second cap; allow at most60seconds finalization within1200providerlease","Retain incomplete outcomes; no automatic replay"])
    body = canonical(spec)
    if len(body) >= 48*1024:
        raise ValueError("CPU contract exceeds existing private relay bound")
    spec["contract_id"] = sha256(body).hexdigest()
    RUNTIME.mkdir()
    base.write(RUNTIME/"CONTRACT_FROZEN.json",spec)
    return dict(status="CPU_MOTION_READOUT_FROZEN",contract_id=spec["contract_id"],spec_bytes=len(body),gpu_seconds=0)


def load():
    spec = base.read(RUNTIME/"CONTRACT_FROZEN.json")
    if sha256(canonical({k:v for k,v in spec.items() if k != "contract_id"})).hexdigest() != spec["contract_id"]:
        raise ValueError("CPU frozen contract digest differs")
    if {"worker.py":sha256((HERE/"worker.py").read_text(encoding="utf8").encode()).hexdigest()} != spec["sources_sha256"]:
        raise ValueError("frozen CPU worker source changed")
    return spec


def prepare(spec):
    texts = {"worker.py":(HERE/"worker.py").read_text(encoding="utf8")}
    latest = (datetime.now(timezone.utc)+timedelta(hours=3)).isoformat()
    runtime = dict(spec,latest_compute_start_utc=latest,active_shard=1)
    code = (f"SOURCES = {texts!r}\n"+"exec(compile(SOURCES['worker.py'],'frozen-cpu-motion-worker','exec'))\n"+f"cloud_job({runtime!r})\n")
    compile(code,"cpu-motion-notebook","exec")
    target = RUNTIME/"shard_01"
    target.mkdir(exist_ok=False)
    base.write(target/"notebook.ipynb",dict(nbformat=4,nbformat_minor=5,metadata=notebook_metadata(),cells=[dict(cell_type="code",id="cpu-action-motion",
        execution_count=None,outputs=[],metadata={},source=code.splitlines(True))]))
    prepared = dict(contract_id=spec["contract_id"],shard=1,ref=spec["cloud_ref"],notebook=base.proof(target/"notebook.ipynb"),
                    sources=spec["sources"],kernel_sources=spec["kernel_sources"],latest_compute_start_utc=latest,automatic_replay=False)
    base.write(target/"SHARD_PREPARED.json",prepared)
    return prepared


def notebook_metadata():
    return dict(kernelspec=dict(display_name="Python 3",language="python",name="python3"),
                language_info=dict(name="python",version="3.13"))


def submit(spec):
    from research.b1_remaining_kaggle_20261025.batch_bridge import targeted_absence
    from research.b1_remaining_kaggle_20261025.dataset_transport import metadata
    from research.b1_remaining_kaggle_20261025.reference_dispatch import single_save_transport
    from research.kaggle_adapter_20261024.account import authenticated_api
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest,KernelExecutionType
    target = RUNTIME/"shard_01"
    prepared = base.read(target/"SHARD_PREPARED.json")
    if (prepared["notebook"] != base.proof(target/"notebook.ipynb") or prepared["contract_id"] != spec["contract_id"]
            or prepared["sources"] != spec["sources"] or prepared["kernel_sources"] != spec["kernel_sources"]):
        raise ValueError("frozen CPU preparation differs")
    if any(p.exists() for p in (ROOT/"STOP",RUNTIME/"STOP",target/"STOP",target/"SAVE_ATTEMPT.json")):
        raise RuntimeError("STOP or original CPU Save intent requires reconciliation")
    if datetime.now(timezone.utc) >= datetime.fromisoformat(prepared["latest_compute_start_utc"]):
        raise RuntimeError("unsent CPU preparation expired; preserve it")
    relay = base.transport.checked_relay(ROOT,spec,RUNTIME)
    base.transport.verify_refreshable_delivery(ROOT,relay)
    api = authenticated_api()
    for reference in spec["sources"]:
        slug,version = reference.rsplit("/",1)
        if metadata(api,slug) != {"private":True,"version":int(version)}:
            raise ValueError("private CPU action input version differs")
    absence = targeted_absence(api,spec["cloud_ref"],{"ref":"lotus30/doastra-ab-b-so100-preflight-20261110-001"})
    base.write(target/"SAVE_ATTEMPT.json",dict(contract_id=spec["contract_id"],shard=1,ref=spec["cloud_ref"],notebook=prepared["notebook"],
        absence=absence,enable_gpu=False,enable_tpu=False,enable_internet=False,automatic_replay=False,at=datetime.now(timezone.utc).isoformat()))
    request = ApiSaveKernelRequest()
    request.slug,request.new_title = spec["cloud_ref"],spec["cloud_ref"].split("/")[1]
    request.text = (target/"notebook.ipynb").read_text(encoding="utf8")
    request.language,request.kernel_type,request.is_private = "python","notebook",True
    request.enable_gpu = request.enable_tpu = request.enable_internet = False
    request.dataset_data_sources,request.kernel_data_sources = spec["sources"],spec["kernel_sources"]
    request.session_timeout_seconds = spec["shards"][0]["lease_seconds"]
    request.kernel_execution_type = KernelExecutionType.SAVE_AND_RUN_ALL
    with api.build_kaggle_client() as client,single_save_transport(client):
        saved = client.kernels.kernels_api_client.save_kernel(request).to_dict()
    base.write(target/"SAVE_RESPONSE.json",saved)
    if saved["versionNumber"] != 1 or saved["ref"] != "/code/"+spec["cloud_ref"]:
        raise ValueError("unexpected CPU Save identity; reconcile original intent")
    return {k:saved[k] for k in ("ref","kernelId","versionNumber")}


def operation(name):
    configure()
    if name == "freeze":
        return freeze()
    spec = load()
    if name == "prepare":
        return prepare(spec)
    if name == "bind-relay":
        return base.transport.bind_relay(ROOT,spec,RUNTIME,"e74fae5602e6261253e4d8cd6471a60b20ebe5e9")
    relay = base.transport.relay_module(ROOT)
    with relay.writer(RUNTIME/"control_shard_01"):
        if name == "submit":
            return submit(spec)
        if name == "publish":
            return base.transport.publish_shard(ROOT,spec,1,RUNTIME/"shard_01",True)
        if not (RUNTIME/"shard_01/drive_relay/TRANSFER_ATTEMPT.json").exists():
            sys.path.insert(0,str(HERE.parent))
            import watch_formal
            return watch_formal.read_once(RUNTIME/"shard_01")
        return base.transport.observe_shard(ROOT,spec,1,RUNTIME/"shard_01")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("operation",choices=("freeze","prepare","bind-relay","submit","publish","observe"))
    print(json.dumps(operation(cli.parse_args().operation),indent=2))
