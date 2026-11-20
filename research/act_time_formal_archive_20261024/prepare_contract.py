"""Bind real formal36 metadata while retaining explicit unavailable assets."""
import json
from pathlib import Path
import tarfile
from research.act_time_20261021.formal_contract import read, file_sha, validate, digest, REQUIRED

ROOT = Path(__file__).resolve().parents[2]


def prepare(target):
    target = Path(target).resolve()
    target.relative_to(ROOT)
    c = read(ROOT/'plans/act_time_20261021/FORMAL36_PROPOSAL_001.json')
    original_scope = digest(c['scientific_scope'])
    decision = read(ROOT/'plans/act_time_20261021/FORMAL36_SCOPE_DECISION_001.json')
    if decision['approved_scientific_scope_sha256'] != original_scope:
        raise ValueError('Original scope decision differs')
    run = ROOT/'reports/pusht_persistence_recovery_20261024/gpu001'
    acceptance = read(run/'FINAL_ACCEPTANCE.json')
    if acceptance['status'] != 'FOUR_FORMAL_MODELS_PROVIDER_VERIFIED' or acceptance['release']['status'] != 'RELEASE_CONFIRMED':
        raise ValueError('Actual producer acceptance required')
    target.mkdir(parents=True,exist_ok=False)
    c['bindings'] = {key:dict(status='UNBOUND') for key in REQUIRED}
    def put(key,relative,raw):
        p=target/relative;p.parent.mkdir(parents=True,exist_ok=True)
        with p.open('xb') as f:f.write(raw)
        c['bindings'][key]=dict(status='BOUND',path=relative,bytes=p.stat().st_size,sha256=file_sha(p))
    for key,relative in [('reservation','reports/dispatch_admission_20261022/ACT_ROOT_RESERVATION_RECEIPT_001.json'),
                         ('scope_decision','plans/act_time_20261021/FORMAL36_SCOPE_DECISION_001.json'),
                         ('qualification_plan','plans/act_time_20261021/FORMAL36_QUALIFICATION_DECISION_001.json'),
                         ('data_manifest','deliverables/pusht_dataset192_20261022/manifest.json'),
                         ('dataset_admission','deliverables/pusht_dataset192_20261022/ADMISSION_RECEIPT.json')]:
        put(key,relative,(ROOT/relative).read_bytes())
    for key,name in [('model_manifest','MODEL_MANIFEST.json'),('model_provider_ref','CHECKPOINT_PROVIDER_REF.json'),
                     ('final_receipt','FINAL_COMMITTED.json'),('training_run','RUN.json'),('training_terminal','TERMINAL.json')]:
        relative='outputs/deliverables/pusht_formal_act_20261022/96_7101/'+name
        p=run/'RETURNED'/relative;ref=acceptance['returned_files']['files'][relative]
        if p.stat().st_size!=ref['bytes'] or file_sha(p)!=ref['sha256']:
            raise ValueError('Returned training metadata differs')
        put(key,'inputs/model/'+name,p.read_bytes())
    m=read(target/c['bindings']['model_manifest']['path'])
    dataset=read(target/c['bindings']['data_manifest']['path'])
    if digest(dataset['stats'])!=m['normalization_sha256']:
        raise ValueError('Actual base24 statistics differ')
    put('statistics','inputs/model/statistics.json',json.dumps(dataset['stats'],sort_keys=True).encode())
    packet=ROOT/'reports/pusht_vm_loss_recovery_20261024/package001/SOURCE_PACKET.tar'
    if file_sha(packet)!='0901cdf02f29143bbcf0b7859800f918880e65c91c6b6244bc02a726fba0a209':
        raise ValueError('Original configuration source differs')
    with tarfile.open(packet) as tf:
        put('config','inputs/model/config.json',tf.extractfile('formal/model_assets/config.json').read())
    if c['bindings']['config']['sha256']!=m['config_sha256']:
        raise ValueError('Original model config mismatch')
    c['model_identity']=m['identity']
    c['status']='ACTUAL_METADATA_BOUND_MISSING_RUNTIME_ASSETS_NOT_LAUNCHABLE'
    missing=validate(c,target,require_bound=False)
    if digest(c['scientific_scope'])!=original_scope:raise ValueError('Scientific scope changed')
    (target/'CONTRACT.json').write_text(json.dumps(c,indent=2)+'\n')
    result=dict(status=c['status'],missing=missing,scope_sha256=original_scope,
        contract_sha256=file_sha(target/'CONTRACT.json'),episodes=36,optimizer_updates=0,
        model_loads=0,cloud_calls=0,owner_note='Original scientific reservation owner retained; current chat execution ownership must be bound separately in future host')
    (target/'PREPARED.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    import sys
    print(json.dumps(prepare(sys.argv[1])))
