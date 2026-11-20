"""Reconcile later mainline delivery without claiming consumer data restoration."""
import hashlib
import json
from pathlib import Path
import shutil
from .platform_v1.data_transport import validate_reference

ROOT=Path(__file__).resolve().parents[2]

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    upstream=ROOT/'reports/pusht_dataset192_cloud_readback_20261023/run001'
    final_path=upstream/'FINAL_ACCEPTANCE.json'
    final=json.loads(final_path.read_text(encoding='utf-8'))
    if final['status']!='DATA192_FRESH_CPU_INDEPENDENT_READBACK_VERIFIED_RELEASED':
        raise ValueError('Original upstream completion absent')
    manifest_path=upstream/'RETURNED/SCIENTIFIC_METADATA/manifest.json'
    evidence=ROOT/'reports/pusht_formal_act_20261024/package003/packet/formal/evidence'
    admission_path=evidence/'ADMISSION_RECEIPT.json';ref_path=evidence/'DATASET_PROVIDER_REF.json'
    admission=json.loads(admission_path.read_text());ref=json.loads(ref_path.read_text())
    manifest=json.loads(manifest_path.read_text());readback=final['final']['full_readback']
    validate_reference(ref)
    if not (sha(manifest_path)==ref['manifest_sha256']==admission['manifest_sha256']==readback['manifest_sha256']):
        raise ValueError('Mainline manifest identity differs')
    if sha(admission_path)!=readback['admission_sha256']:raise ValueError('Admission bytes differ')
    if ref['artifact']!=final['final']['artifact']['artifact'] or ref['parts']!=final['final']['artifact']['parts']:
        raise ValueError('Provider delivery differs')
    if (ref['artifact']['sha256'],ref['artifact']['bytes'],len(ref['parts']))!=(
            readback['sha256'],readback['bytes'],readback['verified_parts']):
        raise ValueError('Readback coverage differs')
    if (admission['registered'],admission['new_attempted'],admission['new_raw_audited'],admission['old_raw_audited'])!=(192,32,32,112):
        raise ValueError('Cohort counts differ')
    assets={a['relative_path']:a for a in manifest['assets']}
    selection=admission['selection_asset']
    if assets[selection]['sha256']!=admission['selection_sha256']:raise ValueError('Selection differs')
    destination=ROOT/'reports/pi0_min_train_20261021/mainline_delivery_20261025_001'
    destination.mkdir(exist_ok=False)
    for name,source in [('manifest.json',manifest_path),('ADMISSION_RECEIPT.json',admission_path),('DATASET_PROVIDER_REF.json',ref_path)]:
        shutil.copyfile(source,destination/name)
    interface={'admission_success_status':admission['status'],'selection_asset':selection,'transport_schema':ref['transport_schema']}
    (destination/'INTERFACE.json').write_text(json.dumps(interface,indent=2))
    receipt={'status':'UPSTREAM_DELIVERY_RECONCILED_CONSUMER_RESTORE_PENDING',
        'upstream_acceptance_path':str(final_path.relative_to(ROOT)),'upstream_acceptance_sha256':sha(final_path),
        'files':{p.name:sha(p) for p in destination.iterdir()},
        'archive':ref['artifact'],'verified_upstream_parts':len(ref['parts']),
        'actual_pi0_data_consumed':False,'formal_updates':0,'new_model_calls':0,
        'next':'Restore descriptor and all41parts into fresh consumer paths using data_transport.restore_dataset; safely unpack and run binding.finalize_data. No new dataset collection needed.'}
    (destination/'RECONCILIATION.json').write_text(json.dumps(receipt,indent=2))
    print(json.dumps(receipt))

if __name__=='__main__':main()
