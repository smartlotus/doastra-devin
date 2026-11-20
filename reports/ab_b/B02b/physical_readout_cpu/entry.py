"""Reuse the existing CPU notebook/Save/Drive adapter for one readonly archive."""
import argparse
from datetime import datetime,timezone
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"motion_readout_cpu"))
import cpu_entry as launcher
ROOT,base = launcher.ROOT,launcher.base
RUNTIME = ROOT/".runtime/ab_b_local_20261110/physical_readout_cpu_001"


def freeze():
    if RUNTIME.exists() or (ROOT/"STOP").exists():
        raise RuntimeError("preserve existing physical CPU run or STOP")
    runtime = ROOT/".runtime/ab_b_local_20261110/native_calibration_qualification_001"
    paths = [runtime/p for p in ("CONTRACT_FROZEN.json","shard_01/ARCHIVE_ACCEPTANCE.json","shard_01/drive_relay/AB_B_B02A_RESULT.json")]
    frozen,accepted,compact = [base.read(p) for p in paths]
    if (frozen["contract_id"] != accepted["contract_id"] or frozen["contract_id"] != compact["contract_id"]
            or compact["status"] != "NATIVE_LOADER_OBSERVER_QUALIFICATION_PASS"
            or accepted["provider_readback"] != "FULL_BYTE_SHA256_PASS"
            or accepted["compact_result"] != base.proof(paths[2])):
        raise ValueError("actual accepted engineering source differs")
    spec = dict(schema="ab-b-engineering-physical-readout-cpu-frozen-v1",execution_enabled=True,
        purpose="Distinguish robot movement from block movement and sampled contacts in alloldengineering12-controlprefixes",
        authorization_source="USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016 and user current instruction to continue KaggleCPU work whileGPUdepleted",
        compiled_utc=datetime.now(timezone.utc).isoformat(),cloud_ref="lotus30/doastra-ab-b-physical-readout-cpu-20261113-001",
        source=dict(contract_id=frozen["contract_id"],archive=compact["archive"],frozen=base.proof(paths[0]),
                    acceptance=base.proof(paths[1]),compact=base.proof(paths[2])),
        B01_acceptance=frozen["B01_acceptance"],sources=[],kernel_sources=[accepted["compute"]["ref"]+"/1"],
        engineering_physical_root_sha256=frozen["engineering_physical_root_sha256"],
        preread="Only body/joint/geometry name/address metadata was inspected before freeze; no physical trajectory outcome read",
        selection="All5enabledarchivedstreams:sentinel-onplus4fixedmodels;all13statesperstream;no branch/stepselection",
        measurements=["Per-body sampled displacement/path and quaternion-angle change fromreset","Block/goal siteXYdistance at all13states",
                      "Allsampled block contactgeometrypairs/distances, classifyotherbody by actualname/addressmap"],
        limitation="Oneoldengineeringroot,12controlsperbranch;contactsampleabsencecannotexcludeinter-substepcontacts;nocommittedforce/impulsedata;notnativecalibrationgain",
        sources_sha256={"worker.py":sha256((HERE/"worker.py").read_text(encoding="utf8").encode()).hexdigest()},
        enable_gpu=False,enable_tpu=False,enable_internet=False,model_forward_calls=0,
        shards=[dict(id=1,active_seconds=300,lease_seconds=600,archive_cap_bytes=2*1024**2)],
        stop_conditions=["Any oldarchive/member/modelmap/state/control link mismatch","300active+60finalization within600lease","Noautomaticreplayornewnativecalls"])
    body = launcher.canonical(spec)
    spec["contract_id"] = sha256(body).hexdigest()
    RUNTIME.mkdir();base.write(RUNTIME/"CONTRACT_FROZEN.json",spec)
    return dict(status="PHYSICAL_CPU_READOUT_FROZEN",contract_id=spec["contract_id"],gpu_seconds=0,new_controls=0)


def operation(name):
    launcher.HERE,launcher.RUNTIME = HERE,RUNTIME
    launcher.configure()
    return freeze() if name == "freeze" else launcher.operation(name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation",choices=("freeze","prepare","bind-relay","submit","publish","observe"))
    print(json.dumps(operation(parser.parse_args().operation),indent=2))
