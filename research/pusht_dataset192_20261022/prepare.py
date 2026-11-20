"""Freeze the audited192 export inputs; allocate no VM and open no simulation."""
from pathlib import Path
from .source_pool import prepare as source_pool
from research.pusht_act_pool_20261021.portable_unit.manifest import read, digest, atomic, sha

ROOT=Path(__file__).resolve().parents[2]


def run(destination):
    target=Path(destination).resolve()
    target.relative_to((ROOT/'.runtime').resolve())
    target.mkdir(parents=True,exist_ok=False)
    inputs=read(ROOT/'reports/pusht_dataset192_20261022/ADMISSION_INPUTS.json')
    if inputs['status']!='FULL192_AUDIT_RECONCILED':raise ValueError('Full actual192 audit required')
    old=read(ROOT/'reports/pusht_dataset192_20261022/OLD112_PROVIDER_REFS.json')['references']
    selected=inputs['selection']
    refs={}
    for root in selected['large_roots']:
        reference=old[str(root)] if str(root) in old else inputs['new_commits'][str(root)]['raw_provider']
        refs[str(root)]={key:reference[key] for key in ('file_id','bytes','sha256')}
    identity=dict(schema='pusht.complete192.export.v1',collection_contract_id=inputs['collection_contract_id'],
        registered=192,selection=selected,raw_references=refs,
        max_export_array_bytes=32*1024**3,disk_floor_bytes=8*1024**3,
        user_time_cap='NO_USER_CAP',user_CU_cap='NO_USER_CAP',
        native_calls=0,model_calls=0,optimizer_updates=0,
        stats='base24 executed unpadded action-aligned rows only')
    pool_id=digest(identity)
    config=dict(inputs['admission_context'],contract_id=pool_id,
        max_export_array_bytes=identity['max_export_array_bytes'],disk_floor_bytes=identity['disk_floor_bytes'])
    staged=target/'source_data';staged.mkdir()
    source_pool(staged,inputs,pool_id)
    atomic(staged/'ADMISSION_INPUTS.json',inputs)
    experiment=read(ROOT/'plans/pusht_act_pool_20261021/RECIPE_PROPOSAL.json')
    atomic(target/'EXPORT_CONFIG.json',config)
    atomic(target/'EXPERIMENT.json',experiment)
    atomic(target/'RAW_REFERENCES.json',refs)
    atomic(target/'EXPORT_CONTRACT.json',dict(identity,contract_id=pool_id))
    inventory=[dict(relative_path=p.relative_to(target).as_posix(),bytes=p.stat().st_size,sha256=sha(p))
               for p in sorted(target.rglob('*')) if p.is_file()]
    receipt=dict(status='REAL192_EXPORT_INPUTS_PREPARED_NOT_ARRAYS_EXPORTED',pool_contract_id=pool_id,
        collection_contract_id=inputs['collection_contract_id'],selection=selected,assets=inventory,
        raw_download_bytes=sum(v['bytes'] for v in refs.values()),path=str(target),formal_updates=0)
    atomic(ROOT/'reports/pusht_dataset192_20261022/EXPORT_INPUTS_PREPARED.json',receipt)
    return {k:receipt[k] for k in ('status','pool_contract_id','raw_download_bytes')}


if __name__=='__main__':
    import sys,json
    print(json.dumps(run(sys.argv[1])))
