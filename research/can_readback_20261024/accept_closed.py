"""Combine retained R4 metadata with the independently released CPU proof."""
from pathlib import Path
import hashlib
import importlib.util
import json


def accept(root, cpu_run):
    root=Path(root).resolve();cpu_run=Path(cpu_run).resolve();cpu_run.relative_to(root)
    old=root/'reports/branch3_can_r2_20261020/can_act_config_repair_owner_windows_v1'
    read=lambda p:json.loads(Path(p).read_bytes())
    spec=importlib.util.spec_from_file_location('can_original_audit',old/'audit.py')
    audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)
    gpu=read(old/'attempt001/REMOTE_FINAL.json')
    gpu_close=read(old/'attempt001/CONTROLLER_FINAL.json')
    cpu=read(cpu_run/'FINAL_ACCEPTANCE.json');independent=read(cpu_run/'INDEPENDENT_FIVE_OBJECT_AUDIT.json')
    if (gpu_close['release']['status']!='RELEASE_CONFIRMED'
            or cpu['status']!='CAN_R4_INDEPENDENT_FIVE_CAPSULE_READBACK_RELEASED'
            or cpu['release']['status']!='RELEASE_CONFIRMED'
            or independent['small_provider_proof_verified'] is not True):
        raise ValueError('Original GPU and independent CPU release/proof required')
    proof=independent['proof']
    if (proof['status']!='CAN_FIVE_CAPSULES_FRESH_CPU_FULL_SHA_PASS'
            or proof['remote_boot_id']==gpu['remote_boot_id'] or len(proof['verified'])!=5):
        raise ValueError('Independent five-object proof required')
    rows={v['file_id']:v for v in proof['verified']}
    if len(rows)!=5:raise ValueError('Distinct five objects required')
    metadata=root/'.runtime/can_act_config_repair_owner_windows_v1/private/attempt001/closed_result_metadata'
    sink=audit.EvidenceSink()
    sink.files={p.relative_to(metadata).as_posix():bytearray(p.read_bytes()) for p in metadata.rglob('*.json')}
    def verify(ref):
        row=rows[ref['file_id']]
        if (any(row[k]!=ref[k] for k in ('file_id','bytes','sha256','generation'))
                or row['full_provider_readback'] is not True
                or row['started_epoch']<=proof['original_GPU_release_epoch']):
            raise ValueError('Original capsule proof differs')
        return row['bytes']
    result=audit.accept(sink,gpu,read(root/'.runtime/can_act_config_repair_v1/unit_r4/WORK_UNIT.json'),
        read(root/'reports/branch3_can_r2_20261020/can_act_min_train_v1/FINAL_UNIT_PREPARATION_R3.json'),
        '1qieLVVOBdmSlahWJSo4UP_JTg-5GXnVV',verify)
    if result['success'] is not True:raise ValueError('Original engineering acceptance failed')
    result.update(cpu_readback_run=cpu_run.relative_to(root).as_posix(),
        metadata_sha256={k:hashlib.sha256(v).hexdigest() for k,v in sink.files.items()},
        provenance='Retained extracted original JSON evidence; original compressed archive full-readback evidence reused, not re-downloaded or rehashed',
        new_model_calls=0,new_optimizer_updates=0,
        cpu_acceptance_sha256=hashlib.sha256((cpu_run/'FINAL_ACCEPTANCE.json').read_bytes()).hexdigest())
    destination=cpu_run.parent/'COMBINED_R4_ACCEPTANCE.json'
    with destination.open('x',encoding='utf8') as stream:json.dump(result,stream,indent=2)
    return result


if __name__=='__main__':
    root=Path(__file__).resolve().parents[2]
    result=accept(root,root/'reports/branch3_can_r2_20261020/can_r4_cpu_readback_20261024_v4/attempt001')
    print(json.dumps({k:result[k] for k in ('status','success','actual_counts','student')}))
