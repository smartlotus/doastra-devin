"""Small source overlay/config, no assets download, provider or science calls."""
import argparse
import json
from pathlib import Path
import uuid
from research.act_time_20261021.formal_contract import read,file_sha,digest,units
from research.act_time_20261021.formal_ledger import durable_new
from research.act_time_20261021.formal_access import PROTOCOL,OWNER
from research.act_time_kaggle_20261026.revision005.host import ROOT,SEALED
from research.act_time_kaggle_20261026.prepare import CONTRACT_ID
from .worker import PLAN_ID,validate,PARENT


def prepare(destination,settings):
    destination=Path(destination).resolve()
    destination.relative_to(ROOT/'reports/act_time_kaggle_20261026/revision006')
    contract=read(SEALED/'CONTRACT_METADATA_BOUND.json')
    if digest(contract)!=CONTRACT_ID:raise ValueError('Original contract changed')
    cpu=ROOT/'reports/act_time_kaggle_20261026/revision005/packet001'
    if read(cpu/'ACCEPTANCE.json')['status']!='CPU_PRIVATE_BOUNDARY_TWO_ROUND_ACCEPTED_NOT_SCIENTIFIC_ADMISSION':
        raise ValueError('Actual CPU exchange proof required')
    nonce=uuid.uuid4().hex
    identity=dict(protocol=PROTOCOL,scope_id=contract['task'],owner_thread=OWNER,
        contract_sha256=file_sha(SEALED/'CONTRACT_METADATA_BOUND.json'),
        data_manifest_sha256=contract['bindings']['data_manifest']['sha256'],
        model_manifest_sha256=contract['bindings']['model_manifest']['sha256'],
        namespace_parent_id=PARENT,endpoint='lotus30/acttime-prospective006/version/1',notebook_uuid=nonce)
    names=['prepare.py','prospective.py','provider_resume.py','PROSPECTIVE_QUALIFICATION_001.json',
           'revision003/boundary_mailbox.py','revision003/closed_boundary_publisher.py',
           'revision005/probe.py','revision005/host.py','revision005/windows_store_bridge.py']
    names+=['revision006/'+p.name for p in Path(__file__).parent.glob('*.py') if not p.name.startswith('test_')]
    prefix='research/act_time_kaggle_20261026/'
    files={prefix+n:(ROOT/prefix/n).read_bytes().decode('utf8') for n in sorted(names)}
    hashes={name:file_sha(ROOT/name) for name in files}
    allowed={'package_root','private_root','output','access_input','bootstrap_sha256','environment_admission',
             'plan_path','wall_seconds','prior_outer_cap_seconds','provider_cap_evidence'}
    if set(settings)!=allowed:raise ValueError('Exact deployment settings fields required')
    cap=min(43200,settings['wall_seconds'],settings['prior_outer_cap_seconds'])
    cfg=dict(settings,schema='acttime.prospective006.v1',nonce=nonce,kernel_ref='lotus30/acttime-prospective006',
        identity=identity,contract_identity=CONTRACT_ID,plan_id=PLAN_ID,retry=False,unit_seconds=840,
        required_seconds=1200,historical_loads_preserved=2,contract_path='CONTRACT_METADATA_BOUND.json',
        logical_base='/content/acttime-prospective006-'+nonce,units=units(contract),overlay_hashes=hashes)
    cfg['wall_seconds']=cap;validate(cfg)
    destination.mkdir(parents=True,exist_ok=False)
    durable_new(destination/'CONFIG.json',cfg)
    durable_new(destination/'SOURCE_OVERLAY.json',dict(files=files,sha256=hashes))
    missing=[dict(binding=k,path=a['path']) for k,a in contract['bindings'].items()
             if 'path' in a and not (SEALED/a['path']).is_file()]
    result=dict(status='OVERLAY_PREPARED_NOT_GPU_NATIVE_ADMITTED',config_sha256=file_sha(destination/'CONFIG.json'),
        overlay_sha256=file_sha(destination/'SOURCE_OVERLAY.json'),contract_identity=CONTRACT_ID,
        cpu_acceptance_sha256=file_sha(cpu/'ACCEPTANCE.json'),
        cpu_independent_fullbytes_sha256=file_sha(cpu/'INDEPENDENT_PROBE_READBACK.json'),
        bootstrap_read=False,provider_calls=0,science_calls=0,missing_local_binding_files=missing,
        gates=['Actual provider-supported session cap and GPU allocation',
               'Original exactPython plus original training/native dependencies in same boot',
               'All original contract/model/data/native bindings full-byte materialized; original preflight PASS',
               'Original prospective001 globally unconsumed; immutable root host claim before dispatch',
               'Fresh short grant and namespace owned; root host service available',
               'Native180s/one-load/three-query qualification inside this run only; no old qualification retry'],
        expiry_refresh_proven=False)
    durable_new(destination/'PREPARATION.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--destination',required=True);p.add_argument('--settings',required=True)
    a=p.parse_args();print(json.dumps(prepare(a.destination,read(a.settings)),indent=2))
