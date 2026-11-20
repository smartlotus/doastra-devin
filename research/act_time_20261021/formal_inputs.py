"""Consume actual producer metadata; an interface or PREPARED file is not delivery.

DATA192 is published as an ordered, independently verified shard set.  The
formal reader records that transport as a first-class input and leaves the
large96 model binding as the separate gate.  It never treats the descriptor as
the TAR itself and never downloads or reassembles shards during local inspect.
"""
import hashlib
import importlib
import json
from pathlib import Path
from .formal_contract import file_sha,read

DATA='deliverables/pusht_dataset192_20261022'
MODEL='deliverables/pusht_formal_act_20261022/96_7101'
EXPECTED=(DATA+'/manifest.json',DATA+'/ADMISSION_RECEIPT.json',DATA+'/DATASET_PROVIDER_REF.json',
          MODEL+'/MODEL_MANIFEST.json',MODEL+'/CHECKPOINT_PROVIDER_REF.json')


def _validate_ordered_transport(provider_ref):
    """Validate the producer's immutable descriptor and part contract locally."""
    schema='doastra.ordered-tar-shards.v1'
    if provider_ref.get('transport_schema') != schema:
        raise ValueError('DATA192 provider transport schema differs')
    if any(k in provider_ref for k in ('file_id','bytes','sha256')):
        raise ValueError('DATA192 provider reference must not masquerade as a TAR')
    try:
        module=importlib.import_module('research.pusht_dataset192_export_fix_20261023.sharded')
    except ImportError as exc:
        raise ValueError('DATA192 shard validator unavailable') from exc
    if getattr(module,'SCHEMA',None) != schema:
        raise ValueError('DATA192 shard implementation schema differs')
    descriptor=dict(transport_schema=schema, artifact=provider_ref['artifact'],
                    parts=provider_ref['parts'])
    module.validate(descriptor)
    ref=provider_ref.get('descriptor',{})
    if (not ref.get('file_id') or ref.get('tier')!='PROVIDER_API_FULL_BYTE_SHA256_READBACK'
            or type(ref.get('bytes')) is not int or ref['bytes']<=0
            or len(ref.get('sha256','')) != 64):
        raise ValueError('DATA192 descriptor provider receipt is incomplete')
    if (provider_ref.get('delivery_status') !=
            'INDEPENDENT_FULL_READBACK_AND_BOTH_RELEASES_VERIFIED'):
        raise ValueError('DATA192 independent readback/release receipt missing')
    return dict(schema=schema, parts=len(descriptor['parts']),
                artifact_bytes=descriptor['artifact']['bytes'],
                artifact_sha256=descriptor['artifact']['sha256'],
                descriptor_sha256=ref['sha256'],
                descriptor_file_id=ref['file_id'],
                descriptor_bytes=ref['bytes'],
                part_sha256=[p['sha256'] for p in descriptor['parts']],
                validator='research.pusht_dataset192_export_fix_20261023.sharded',
                local_reassembly=False)


def inspect(root):
    root=Path(root)
    missing=[n for n in EXPECTED if not (root/n).is_file()]
    data_missing=[n for n in EXPECTED[:3] if not (root/n).is_file()]
    if data_missing:return dict(status='UNBOUND_DATA',missing=missing)
    manifest=read(root/EXPECTED[0]);admission=read(root/EXPECTED[1]);data_ref=read(root/EXPECTED[2])
    transport=_validate_ordered_transport(data_ref)
    if manifest.get('schema')!='doastra.round2.portable.v1':raise ValueError('Dataset schema differs')
    if admission.get('status')!='PASS_FULL192_AUDIT_PORTABLE96_BASE24_STATS':
        raise ValueError('Actual final dataset admission missing')
    for key,value in dict(registered=192,new_attempted=32,new_raw_audited=32,old_raw_audited=112,selected=96,base=24).items():
        if admission.get(key)!=value:raise ValueError('Dataset audit denominator differs: '+key)
    from research.pusht_act_pool_20261021.portable_unit.manifest import digest
    if digest(manifest['stats'])!=manifest['data']['normalization_sha256']:
        raise ValueError('Actual base24 statistics digest differs')
    msha=file_sha(root/EXPECTED[0]);normal=manifest['data']['normalization_sha256']
    for value in (admission,data_ref):
        if value['manifest_sha256']!=msha or value['normalization_sha256']!=normal:
            raise ValueError('Dataset receipt is not for this manifest/statistics')
    data_result=dict(status='DATA_BOUND_PROVIDER_READBACK',
                     data_source_files={n:file_sha(root/n) for n in EXPECTED[:3]},
                     normalization_sha256=normal,selection_sha256=admission['selection_sha256'],
                     transport=transport)
    if missing:
        return dict(data_result, status='DATA_BOUND_MODEL_UNBOUND', missing=missing,
                    fixed_model=dict(model_id='96_7101',seed=7101,dose=96,step=5000,
                                     required_files=EXPECTED[3:]))
    model=read(root/EXPECTED[3]);checkpoint=read(root/EXPECTED[4])
    if any(model.get(k)!=v for k,v in dict(model_id='96_7101',seed=7101,dose=96,step=5000).items()):
        raise ValueError('Wrong model/seed/dose/final step')
    if model.get('schema')!='doastra.pusht.act-final.v1' or model.get('status')!='FINAL_5000_PROVIDER_VERIFIED':
        raise ValueError('Formal model not delivered')
    if model['data_manifest_sha256']!=msha or model['normalization_sha256']!=normal:
        raise ValueError('Formal model/data statistics differ')
    if model['selection_sha256']!=admission['selection_sha256']:
        raise ValueError('Formal model selection differs')
    if model['provider_ref_sha256']!=file_sha(root/EXPECTED[4]):raise ValueError('Checkpoint provider receipt differs')
    if (checkpoint.get('tier')!='PROVIDER_API_FULL_BYTE_SHA256_READBACK'
            or checkpoint.get('checkpoint_sha256')!=model['checkpoint_sha256']
            or checkpoint.get('checkpoint_bytes')!=model['checkpoint_bytes']):
        raise ValueError('Formal checkpoint bytes not verified')
    return dict(data_result, status='PRODUCER_METADATA_MATCHED_NOT_NATIVE_LAUNCH_ADMISSION',
                source_files={n:file_sha(root/n) for n in EXPECTED},checkpoint=checkpoint)


def verify_cloud_dataset(unpack_root):
    """Use the existing four production checks when the actual archive is staged in cloud."""
    from research.pusht_act_pool_20261021.portable_unit.manifest import verify
    from research.pusht_act_pool_20261021.portable_unit.dataset_adapter import validate_selection,check_stats
    from research.pusht_act_pool_20261021.portable_unit.pool_provenance import validate_pool_sources
    m=verify(unpack_root);validate_selection(m,unpack_root);check_stats(unpack_root,m)
    validate_pool_sources(unpack_root,m)
    return m


if __name__=='__main__':
    import argparse,json
    p=argparse.ArgumentParser();p.add_argument('--root',required=True)
    print(json.dumps(inspect(p.parse_args().root),indent=2))
