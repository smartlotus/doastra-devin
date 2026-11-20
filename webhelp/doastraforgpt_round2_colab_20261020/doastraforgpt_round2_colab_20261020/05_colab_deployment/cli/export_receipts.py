"""Copy small completed qualification evidence from Drive for CLI download."""
from pathlib import Path
import hashlib
import json
import zipfile
import uuid
import os

BASE=Path("/content/doastra_round2")
DRIVE=Path("/content/drive/MyDrive/doastra_round2")
RUN=DRIVE/"b1_qualification/b1_r2_q_b36d28036974"
terminal=json.loads((RUN/"TERMINAL.json").read_text())
qualification=json.loads((RUN/"QUALIFICATION.json").read_text())
if terminal!=qualification or qualification.get("status")!="PASS":
    raise ValueError("Only the completed exact qualification may be exported here")
if qualification["actual_optimizer_updates"]!=3 or qualification["formal_optimizer_updates"]!=0:
    raise ValueError("Qualification accounting differs")
owner=json.loads((BASE/"RUNTIME_OWNER.json").read_text())
if owner["owner_chat"]!="01a158e1-23f9-7570-80d0-b95fceef8c86":
    raise ValueError("Runtime owner changed")
paths=[p for p in RUN.rglob("*") if p.is_file() and p.suffix in (".json",".jsonl")]
logs=[p for p in (DRIVE/"b1_qualification_logs").glob("qualify-*.log") if p.is_file()]
if sum(p.stat().st_size for p in paths+logs)>32*1024**2:
    raise ValueError("Evidence export exceeds32MiB")
output=BASE/("B1_CLI_QUALIFICATION_"+uuid.uuid4().hex[:12]+".zip")
with zipfile.ZipFile(output,"x",compression=zipfile.ZIP_DEFLATED) as z:
    for p in paths:z.write(p,"run/"+p.relative_to(RUN).as_posix())
    for p in logs:z.write(p,"logs/"+p.name)
    z.writestr("RUNTIME_OWNER.json",json.dumps(owner,indent=2))
    z.writestr("INPUT_IDENTITY.json",json.dumps(dict(
        contract_id="adf631e2e1f9cedf09ddf996e27ea95a1da2ca596b51d403e1d022f99539737c",
        raw_archive_sha256="4c43f70967fbad01ba084b1b2a46f4f435d77a50a71f8cfd25b4ba12d1516a92",
        compressed_archive_sha256="49e1dca4c3169be83c75ae1ea897fe12c2b5e873502275d131feef5ceeb6fa25"),indent=2))
receipt=dict(status="ACTUAL_B1_GPU_QUALIFICATION_EVIDENCE_EXPORTED",archive=str(output),
             bytes=output.stat().st_size,sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
             full_checkpoint_objects_included=False,run=str(RUN))
target=BASE/"B1_CLI_EXPORT_RECEIPT.json"
temp=target.with_name(target.name+"."+uuid.uuid4().hex+".tmp")
with temp.open("x") as f:json.dump(receipt,f,indent=2)
os.replace(temp,target)
status=json.loads((RUN/"STATUS.json").read_text())
mirror=BASE/"B1_CLI_STATUS.json"
temp=mirror.with_name(mirror.name+"."+uuid.uuid4().hex+".tmp")
with temp.open("x") as f:json.dump(dict(status,run=str(RUN),projection="Drive worker STATUS read-only copy"),f,indent=2)
os.replace(temp,mirror)
print(json.dumps(receipt,indent=2))
