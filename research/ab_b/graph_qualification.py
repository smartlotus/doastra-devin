"""Freeze a distinct G05 CUDA Graph runtime with exact native restore pairs."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys

from cloud_preflight import ENV_COMMIT, MODULES, SOURCES, proof, read, write
from cloud_qualification import atomic_json, bind_drive, cloud_body, submit, supervise


TARGET = Path(".runtime/ab_b_local_20261110/graph_qualification_001")
REF = "lotus30/doastra-ab-b-so100-graph-20261110-001"
RUN_ID = "ab-b-b01-graph-so100-20261110-001"
MESA_TARGET = Path(".runtime/ab_b_local_20261110/graph_mesa_qualification_001")
MESA_REF = "lotus30/doastra-ab-b-so100-graph-mesa-20261110-001"
MESA_RUN_ID = "ab-b-b01-graph-mesa-so100-20261110-001"
PARENT = Path(".runtime/ab_b_local_20261110/cloud_native_001")


def prepare(project, target, ref=REF, run_id=RUN_ID, vendor="NVIDIA"):
    parent = read(project/PARENT/"FREEZE.json")
    accepted = read(project/PARENT/"ACCEPTANCE.json")
    if accepted["status"] != "B01_NATIVE_QUALIFICATION_ACCEPTED":
        raise ValueError("accepted eager engineering source required")
    library = {"NVIDIA":"/usr/local/nvidia/lib64/libEGL_nvidia.so.0",
               "Mesa":"/usr/lib/x86_64-linux-gnu/libEGL_mesa.so.0"}[vendor]
    spec = dict(parent["spec"], run_id=run_id, teacher_backend="cuda_graph_unet", initial_controls=0, measure_queries=True,
                render_vendor=vendor,
                active_seconds=1200, latest_compute_start_utc=(datetime.now(timezone.utc)+timedelta(hours=3)).isoformat(),
                limits=dict(controls=416,physics_steps=20800,resets=8,renders=450,restores=17,
                            teacher_queries=32,teacher_nfe=808,teacher_preparation_nfe=8,fte_queries=32))
    spec["native_lock_function"] = read(project/".runtime/ab_a_cloud/ab_a_a02_native_20261110_005/SAVE_ATTEMPT.json")["spec"]["native_lock_function"]
    sources = {name:Path(__file__).with_name(name).read_text(encoding="utf8") for name in (
        "qualification.py","native_state.py","native_policy.py","serving.py","cuda_graph.py")}
    for name in ("native_state.py","serving.py"):
        if hashlib.sha256(sources[name].encode()).hexdigest()!=parent["sources_sha256"][name]:
            raise ValueError("native packet or serving semantics changed")
    inherited = {name:subprocess.check_output(["git","show",f"{ENV_COMMIT}:research/ab_a/{name}"],cwd=project).decode("utf8") for name in MODULES}
    body = (
        "from datetime import datetime,timezone\nimport hashlib,json,os,sys,tempfile,subprocess\nfrom pathlib import Path\n"
        +inspect.getsource(read)+"\n"+inspect.getsource(write)+"\n"+inspect.getsource(proof)+"\n"
        +inspect.getsource(atomic_json)+"\n"+inspect.getsource(supervise)+"\n"+inspect.getsource(cloud_body)+"\n"
        +"with tempfile.TemporaryDirectory(prefix='ab-b-graph-code-') as temp:\n"
        +"    qualification_modules=Path(temp)\n"
        +"    icd=qualification_modules/'selected_egl.json'\n"
        +f"    icd.write_text(json.dumps(dict(file_format_version='1.0.0',ICD=dict(library_path={library!r}))))\n"
        +"    os.environ['__EGL_VENDOR_LIBRARY_FILENAMES']=str(icd)\n"
        +f"    for name,body in {inherited!r}.items():\n        (qualification_modules/name).write_text(body,encoding='utf8')\n"
        +"    (qualification_modules/'ab_b').mkdir()\n"
        +f"    for name,body in {sources!r}.items():\n        (qualification_modules/'ab_b'/name).write_text(body,encoding='utf8')\n"
        +"    sys.path.insert(0,str(qualification_modules))\n"+f"    cloud_body({spec!r})\n")
    compile(body,ref,"exec")
    for name,source in sources.items():
        compile(source,name,"exec")
    target.mkdir(exist_ok=False)
    write(target/"notebook.ipynb",dict(nbformat=4,nbformat_minor=5,
        metadata={"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"}},
        cells=[dict(cell_type="code",id="ab-b-graph-native",execution_count=None,metadata={},outputs=[],source=body.splitlines(True))]))
    frozen = dict(ref=ref,run_id=run_id,version=1,sources=SOURCES,notebook=proof(target/"notebook.ipynb"),
        spec={key:value for key,value in spec.items() if key!="native_lock_function"},
        source_commit=ENV_COMMIT,sources_sha256={name:hashlib.sha256(body.encode()).hexdigest() for name,body in sources.items()},
        parent_acceptance=proof(project/PARENT/"ACCEPTANCE.json"),prior_controls=0,maximum_new_controls=416,
        maximum_total_controls=416,authorization="USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016",
        additional_monetary_cost_usd=0,automatic_replay=False,render_vendor=vendor,
        question="Do four graph-DDIM25 and four unchanged FTE cases repeat exact actions, native states and observations under a frozen runtime, including cross-process STOP with a partial H6 queue?",
        legacy_action_identity="The previous eager archive is preserved. This distinct backend has a known floating-point action digest difference and requires its own teacher screen after native and storage qualification.")
    write(target/"FREEZE.json",frozen)
    return {key:frozen[key] for key in ("ref","run_id","notebook","maximum_new_controls","render_vendor")}


def observe(project, target, ref=REF, run_id=RUN_ID):
    import requests
    from research.kaggle_adapter_20261024.account import authenticated_api
    from kagglesdk.kernels.types.kernels_api_service import (
        ApiGetKernelRequest,ApiGetKernelSessionStatusRequest,ApiListKernelSessionOutputRequest,
    )

    frozen,saved = read(target/"FREEZE.json"),read(target/"SAVE_RESPONSE.json")
    if frozen["ref"]!=ref or frozen["notebook"]!=proof(target/"notebook.ipynb"):
        raise ValueError("graph qualification source drift")

    def request(kind):
        value=kind()
        value.user_name,value.kernel_slug=ref.split("/")
        return value

    api=authenticated_api()
    with api.build_kaggle_client() as client:
        service=client.kernels.kernels_api_client
        kernel=service.get_kernel(request(ApiGetKernelRequest))
        meta=kernel.metadata
        if (meta.ref,meta.id,meta.current_version_number,meta.is_private)!=(ref,saved["kernelId"],1,True):
            raise ValueError("exact graph qualification Save differs")
        code=lambda book:["".join(cell["source"]) for cell in book["cells"] if cell["cell_type"]=="code"]
        if code(json.loads(kernel.blob.source))!=code(read(target/"notebook.ipynb")):
            raise ValueError("saved graph qualification source differs")
        status=service.get_kernel_session_status(request(ApiGetKernelSessionStatusRequest)).status.name
        result=dict(ref=ref,kernel_id=meta.id,version=1,provider_status=status,automatic_replay=False,
                    notebook_sha256=frozen["notebook"]["sha256"],observed_utc=datetime.now(timezone.utc).isoformat())
        if status not in {"COMPLETE","ERROR","CANCELED","CANCELLED","CANCEL_ACKNOWLEDGED"}:
            return result
        query=request(ApiListKernelSessionOutputRequest)
        query.page_size=50
        listing=service.list_kernel_session_output(query)
    if listing.next_page_token:
        raise ValueError("graph output index exceeded bound")
    files={entry.file_name:entry for entry in listing.files or []}
    name=frozen["spec"]["result_name"]
    if name not in files:
        raise ValueError("graph compact output unavailable")
    with requests.get(files[name].url,stream=True,timeout=(15,30)) as response:
        response.raise_for_status()
        raw=response.raw.read(65537,decode_content=True)
    if len(raw)>65536:
        raise ValueError("graph compact output exceeded bound")
    payload=json.loads(raw)
    if payload["run_id"]!=run_id or payload["automatic_replay"]:
        raise ValueError("graph output run differs")
    result.update(result=payload,result_sha256=hashlib.sha256(raw).hexdigest())
    terminal=target/"COMPUTE_TERMINAL.json"
    if terminal.exists():
        prior=read(terminal)
        if prior["result_sha256"]!=result["result_sha256"]:
            raise ValueError("exact graph output changed")
        return prior
    write(terminal,result)
    return result


def accept(project, target, ref=REF, run_id=RUN_ID):
    frozen=read(target/"FREEZE.json")
    terminal=read(target/"COMPUTE_TERMINAL.json")
    publication=read(target/"drive_relay/TRANSFER_RECEIPT.json")
    compact=target/"drive_relay"/frozen["spec"]["result_name"]
    result=read(compact)
    compute=publication["compute"]
    if (frozen["notebook"]!=proof(target/"notebook.ipynb") or frozen["ref"]!=ref
            or frozen["run_id"]!=run_id or frozen["spec"]["run_id"]!=run_id
            or result["run_id"]!=run_id or terminal["provider_status"]!="COMPLETE"
            or terminal["notebook_sha256"]!=frozen["notebook"]["sha256"]
            or terminal["result_sha256"]!=proof(compact)["sha256"] or result!=terminal["result"]
            or (compute["ref"],compute["kernel_id"],compute["version"],compute["run_id"])!=
               (ref,terminal["kernel_id"],1,run_id)
            or publication["status"]!="FULL_BYTE_SHA256_PASS" or publication["automatic_replay"]
            or publication["compact_results"]!=[dict(name=compact.name,**proof(compact))]
            or publication["uploaded"]["sha256"]!=result["archive"]["sha256"]
            or publication["uploaded"]["bytes"]!=result["archive"]["bytes"]
            or publication["uploaded"]["provider_readback"]!="FULL_BYTE_SHA256_PASS"
            or publication["folder_id"]!=read(target/"DRIVE_BINDING.json")["folder_id"]):
        raise ValueError("graph backend compute and durable archive identity differ")
    if result["status"]!="B01_EIGHT_CUT_NATIVE_PARITY_PASS":
        accepted=dict(status="B01_TERMINAL_EVIDENCE_ARCHIVED_QUALIFICATION_FAILED",run_id=run_id,
                      compact=result,publication=publication,B02_admitted=False)
    else:
        matrix=result["matrix"]
        counts=matrix["counts"]
        rows=matrix["cases"]
        members={row["path"]:row for row in result["archive"]["members"]}
        matrix_bytes=(json.dumps(matrix,allow_nan=False)+"\n").encode()
        expected_controls=sum(6+2*row["compared_controls"] for row in rows)
        expected_teacher=2*sum(row["queries_each_branch"] for row in rows if row["policy"]=="ddim25")
        expected_fte=2*sum(row["queries_each_branch"] for row in rows if row["policy"]=="fte6")
        if (matrix["teacher_backend"]!="cuda_graph_unet" or result["failure"] is not None or counts["run_id"]!=run_id
                or members["MATRIX.json"]!=dict(path="MATRIX.json",bytes=len(matrix_bytes),sha256=hashlib.sha256(matrix_bytes).hexdigest())
                or [row["case"] for row in rows]!=list(range(1,9))
                or [row["policy"] for row in rows]!=["ddim25"]*4+["fte6"]*4
                or [row["fte_seed"] for row in rows]!=[None]*4+[6101,6101,6102,6102]
                or len({row["physical_root_sha256"] for row in rows})!=8
                or [row["external_stop_resume"] for row in rows]!=[True]+[False]*7
                or any(not 0<row["compared_controls"]<=23 for row in rows)
                or counts["controls"]!=expected_controls or expected_controls>416
                or counts["physics_steps"]!=50*expected_controls or counts["resets"]!=8
                or counts["restores"]!=17 or counts["renders"]!=expected_controls+25
                or counts["teacher_queries"]!=expected_teacher or expected_teacher>32
                or counts["teacher_preparation_nfe"]!=8 or counts["teacher_nfe"]!=25*expected_teacher+8
                or counts["fte_queries"]!=expected_fte or expected_fte>32
                or counts["optimizer_updates"]!=0 or counts["pending"] is not None
                or [row["case"] for row in matrix["render_devices"]]!=list(range(2,9))
                or any(row["vendor"]!=frozen["render_vendor"] for row in matrix["render_devices"])):
            raise ValueError("graph backend matrix or cumulative work differs")
        required={"PAUSED.json","PAUSED_NATIVE.npz","STOP_CONSUMED.json","RESUME_PROCESS.json","QUERY_TIMING.jsonl"}
        if not required.issubset(members):
            raise ValueError("graph backend pause or timing evidence missing")
        accepted=dict(status="B01_NATIVE_QUALIFICATION_ACCEPTED",run_id=run_id,counts=counts,
                      matrix=matrix,publication=publication,B02_requires_own_freeze=True)
    destination=target/"ACCEPTANCE.json"
    if destination.exists():
        if read(destination)!=accepted:
            raise ValueError("graph acceptance changed")
        return read(destination)
    write(destination,accepted)
    return accepted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation",choices=("prepare","bind-drive","submit","observe","accept"))
    parser.add_argument("--project-root",type=Path,required=True)
    parser.add_argument("--mesa",action="store_true")
    args = parser.parse_args()
    project = args.project_root.resolve(strict=True)
    sys.path.insert(0,str(project))
    target,ref,run_id,vendor = ((MESA_TARGET,MESA_REF,MESA_RUN_ID,"Mesa") if args.mesa else (TARGET,REF,RUN_ID,"NVIDIA"))
    action = {"prepare":lambda p,t:prepare(p,t,ref,run_id,vendor),
              "bind-drive":lambda p,t:bind_drive(p,t,run_id),"submit":lambda p,t:submit(p,t,ref,run_id),
              "observe":lambda p,t:observe(p,t,ref,run_id),
              "accept":lambda p,t:accept(p,t,ref,run_id)}[args.operation]
    try:
        print(json.dumps(action(project,project/target),indent=2))
    except Exception as error:
        raise SystemExit(f"Graph qualification {args.operation} stopped ({type(error).__name__}).") from None


if __name__ == "__main__":
    main()
