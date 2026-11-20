"""Bounded native-reset CPU profile;never relax the static audit profile."""
import hashlib
import importlib.util
from pathlib import Path
import tarfile
import json

PROFILE_SHA256='229a853561dd8489bcfecaf03d64beaefbe3c971193a429f9b329d8291accea3'
RUN_ID='ab_a_next_a2_native_reset_20261113_002'
REF='lotus30/doastra-ab-a-next-a2-native-reset-20261113-002'
REQUIRED={'INPUTS.json','cloud_journal_audit.py','frozen_rng_cpu.py','frozen_rng_worker.py','native_reset_cpu.py','native_reset_worker.py','NATIVE_MANIFEST.json','COMPUTE.json','MANIFEST.json'}
OPTIONAL={'NATIVE_RESET_AUDIT.json','NATIVE_RESET_PROGRESS.json','NATIVE_RESET_RECORDS.json'}


def verify_payload(path,spec,base):
    base.verify_members(path,spec['archive']);indexed={r['name']:r for r in spec['archive']['files']}
    with tarfile.open(path,'r:gz') as archive:
        def read(name):
            with archive.extractfile(name) as stream:return json.load(stream)
        manifest=read('MANIFEST.json');expected={n:r for n,r in indexed.items() if n!='MANIFEST.json'};rows=manifest.get('files')
        base.require(isinstance(rows,list) and len(rows)==len(expected) and len({r['name'] for r in rows})==len(rows)
            and all(r==expected.get(r['name']) for r in rows),'native_reset_internal_manifest_mismatch')
        inputs,compute=read('INPUTS.json'),read('COMPUTE.json')
        base.require(inputs.get('run_id')==compute.get('run_id')==RUN_ID and compute.get('automatic_replay') is False,'native_reset_identity_mismatch')
        base.require(inputs.get('workload')=='retained_home_native_reset_only' and inputs.get('native_api_calls_cap')==256,'native_reset_budget_not_frozen')
        base.require(compute.get('pins_sha256')==indexed['INPUTS.json']['sha256'] and compute.get('source_sha256')==indexed['cloud_journal_audit.py']['sha256'],'native_reset_source_mismatch')
        hashes=inputs.get('source_hashes');source_names=REQUIRED-{'INPUTS.json','COMPUTE.json','MANIFEST.json'}
        base.require(isinstance(hashes,dict) and set(hashes)==source_names and compute.get('code_hashes')==hashes
            and all(hashes[n]==indexed[n]['sha256'] for n in source_names),'native_reset_code_closure_mismatch')
        base.require(all(type(compute.get(k)) is int and compute[k]==0 for k in ('model_loads','policy_queries','optimizer_updates','new_Y_labels','physics_steps','renders')),'native_reset_forbidden_work')
        attempted,completed=compute.get('native_calls'),compute.get('native_api_completed')
        base.require(type(attempted) is int and type(completed) is int and 0<=completed<=attempted<=256,'native_reset_api_cost_invalid')
        base.require(compute.get('status') in {'CPU_COMPUTED_DURABLE_UPLOAD_PENDING','PARTIAL_OR_FAILED_DURABLE_UPLOAD_PENDING'},'native_reset_compute_status')
        if 'NATIVE_RESET_PROGRESS.json' in indexed:
            progress=read('NATIVE_RESET_PROGRESS.json')
            base.require(progress.get('native_calls')==attempted and progress.get('native_api_completed')==completed,'native_reset_progress_cost_mismatch')
        else:base.require(attempted==completed==0 and compute.get('error') is not None,'native_reset_missing_native_intent')
        if compute['status']=='CPU_COMPUTED_DURABLE_UPLOAD_PENDING':
            base.require({'NATIVE_RESET_PROGRESS.json','NATIVE_RESET_AUDIT.json','NATIVE_RESET_RECORDS.json'}<=indexed.keys()
                and attempted==completed and 0<attempted<=256 and compute.get('error') is None,'native_reset_success_evidence_missing')


def profile():
    path=Path(__file__).with_name('ab_a_profile_base.py')
    if not path.exists():path=Path(__file__).with_name('a1_ci_transfer.py')
    if hashlib.sha256(path.read_bytes()).hexdigest()!=PROFILE_SHA256:raise RuntimeError('Frozen transfer profile differs')
    spec=importlib.util.spec_from_file_location('ab_a_native_reset_profile',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.RUN_ID,module.REF=RUN_ID,REF;module.REQUIRED,module.OPTIONAL=REQUIRED,OPTIONAL
    module.verify_payload=verify_payload
    return module


def load_base(path=None):return profile().load_base(path)
def parse_spec(raw,base):return profile().parse_spec(raw,base)
def transfer(spec,opener,base):return profile().transfer(spec,opener,base)


if __name__=='__main__':raise SystemExit(profile().main())
