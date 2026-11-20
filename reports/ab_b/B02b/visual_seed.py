"""Run the final fixed seed2 visual endpoint under a short exact lease."""
from pathlib import Path
from datetime import datetime, timezone
from hashlib import sha256
import argparse,json,os,subprocess,sys
HERE=Path(__file__).resolve().parent;TASK=HERE.parents[2];ROOT=TASK.parents[1]
PREVIOUS=ROOT/".runtime/ab_b_local_20261110/bottleneck_remaining_seed_001";FIRST=ROOT/".runtime/ab_b_local_20261110/bottleneck_formal_002";RUNTIME=ROOT/".runtime/ab_b_local_20261110/bottleneck_remaining_visual_001"
sys.path[:0]=[str(ROOT),str(TASK/"research/ab_b"),str(ROOT/".runtime/ops_ab_b/research/ab_b")]
import bottleneck_contract as contract
def read(p): return json.loads(p.read_bytes())
def configure():
 proxy=os.environ.get("AB_B_KAGGLE_PROXY","http://127.0.0.1:1089");os.environ.setdefault("HTTP_PROXY",proxy);os.environ.setdefault("HTTPS_PROXY",proxy);os.environ.setdefault("AB_B_DRIVE_PROXY",proxy);contract.configure("formal");contract.RUNTIME=RUNTIME.relative_to(ROOT);contract.transport.B02A=contract.RUNTIME;contract.transport.shard_ref=lambda spec,shard: spec["cloud_ref"]
def freeze():
 if RUNTIME.exists(): raise RuntimeError("visual successor already exists")
 old=read(PREVIOUS/"CONTRACT_FROZEN.json");old_id=old["contract_id"];prefix=FIRST/"shard_01/drive_relay/AB_B_B02A_RESULT.json";acceptpath=FIRST/"shard_01/ARCHIVE_ACCEPTANCE.json";auditpath=FIRST/"continuation_002/FIRST_GROUP_AUDIT_CORRECTED.json";compact=read(prefix);accept=read(acceptpath);audit=read(auditpath)
 if compact["status"]!="COMPLETE" or compact["evaluations_count"]!=60 or compact["counts"]["optimizer_updates"]!=3000 or accept["provider_readback"]!="FULL_BYTE_SHA256_PASS" or audit["missing_unaccepted_shards"]!=[2] or len(audit["shards"])!=1: raise ValueError("first seed archive invalid")
 spec=dict(old);spec.pop("contract_id");spec["cloud_ref"]="lotus30/doastra-ab-b-bottleneck-remain-20261111-001-e03v2";spec["purpose"]="Complete final fixed FTE256-V seed2 endpoint under remaining quota";spec["successor_of"]={"contract_id":old_id,"contract":contract.proof(PREVIOUS/"CONTRACT_FROZEN.json")};spec["shards"]= [dict(old["shards"][i]) for i in (0,1)] + [dict(id=3,active_seconds=4100,lease_seconds=4200,cloud_ref=spec["cloud_ref"],archive_cap_bytes=64*1024**2,endpoint_ids=["fte256_v-s2"],limits=dict(controls=20000,physics_steps=1000000,teacher_queries=0,teacher_nfe=0,fte_queries=3340,resets=20,optimizer_updates=1000))];spec["remaining_timing"]={"predecessor_formal_seconds":7846.037684579,"completed_seed2_baseline_seconds":2954.259867674,"last_endpoint_active_cap_seconds":4100,"last_endpoint_lease_seconds":4200,"conservative_stage_upper_seconds":23429.478340723,"stage_cap_seconds":28800};spec["source_commit"]=subprocess.check_output(["git","rev-parse","HEAD"],cwd=TASK).decode().strip();spec["compiled_utc"]=datetime.now(timezone.utc).isoformat();spec["contract_id"]=sha256(json.dumps(spec,sort_keys=True,separators=(",",":")).encode()).hexdigest();RUNTIME.mkdir();contract.write(RUNTIME/"CONTRACT_FROZEN.json",spec);contract.write(PREVIOUS/"VISUAL_SUCCESSOR_FROZEN.json",dict(status="ORIGINAL_THREE_SHARD_CONTRACT_SUPERSEDED_FOR_LAST_ENDPOINT",old_contract_id=old_id,new_contract_id=spec["contract_id"],scientific_calls_replayed=0));return dict(status="VISUAL_SUCCESSOR_FROZEN",contract_id=spec["contract_id"],active_seconds=4100,lease_seconds=4200)
def action(op):
 spec=read(RUNTIME/"CONTRACT_FROZEN.json")
 if op=="prepare": return contract.prepare(ROOT,RUNTIME,3)
 if op=="bind-relay": return contract.transport.bind_relay(ROOT,spec,RUNTIME,"e74fae5602e6261253e4d8cd6471a60b20ebe5e9")
 target=RUNTIME/"shard_03";relay=contract.transport.relay_module(ROOT)
 with relay.writer(RUNTIME/"control_shard_03"):
  if op=="submit": return contract.transport.submit_shard(ROOT,spec,3,target)
  if op=="publish": return contract.transport.publish_shard(ROOT,spec,3,target,True)
  return contract.transport.observe_shard(ROOT,spec,3,target)
def stage_prefix():
 spec=read(RUNTIME/"CONTRACT_FROZEN.json")
 for i in (1,2):
  source=PREVIOUS/f"shard_{i:02d}";target=RUNTIME/f"shard_{i:02d}";(target/"drive_relay").mkdir(parents=True)
  acceptance=read(source/"ARCHIVE_ACCEPTANCE.json");acceptance["contract_id"]=spec["contract_id"]
  (target/"ARCHIVE_ACCEPTANCE.json").write_text(json.dumps(acceptance,indent=2)+'\n',encoding="utf8")
  for name in ("AB_B_B02A_RESULT.json","TRANSFER_RECEIPT.json"):(target/"drive_relay"/name).write_bytes((source/"drive_relay"/name).read_bytes())
if __name__=="__main__":
 # Incident evidence only. Keep the flawed preparer bytes above visible.
 # No path through this module may create or submit another scientific run.
 raise SystemExit("Retired after identity incident. Use collect_final_visual.py for the existing Save only.")
