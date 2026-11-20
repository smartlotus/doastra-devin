"""Recompute and publish one exact prospective A2 shard from cloud storage."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import tarfile

from scoped_pilot_audit import verify_archive


FAMILY = 'ab_a_next_a2_scoped_pilot_20261116'
REF_PREFIX = 'lotus30/doastra-ab-a-a2-scoped-pilot-20261116-s'
PROFILE_SHA = '229a853561dd8489bcfecaf03d64beaefbe3c971193a429f9b329d8291accea3'
REQUIRED={'INPUTS.json','COMPUTE.json','MANIFEST.json','scoped_throughput_cloud.py','SOURCES.xz',
          'PROCESS.tar.gz','PROCESS_MANIFEST.json','THROUGHPUT_RESULT.json'}


def verify_payload(path,spec,base):
    base.verify_members(path,spec['archive'])
    files={row['name']:row for row in spec['archive']['files']}
    with tarfile.open(path,'r:gz') as archive:
        def read(name):
            with archive.extractfile(name) as stream:
                return json.load(stream)
        inputs,compute,result=(read(n) for n in ('INPUTS.json','COMPUTE.json','THROUGHPUT_RESULT.json'))
        members=read('MANIFEST.json')['files']
        base.require(len(members)+1==len(files) and {row['name']:row for row in members}=={
            n:row for n,row in files.items() if n!='MANIFEST.json'},'scientific_outer_manifest_mismatch')
        base.require(inputs['run_id']==compute['run_id']==result['run_id']==spec['run_id']
            and result['binding']==inputs['binding'] and compute['pins_sha256']==files['INPUTS.json']['sha256']
            and compute['source_sha256']==files['scoped_throughput_cloud.py']['sha256']
            and inputs['source_bundle']==files['SOURCES.xz']
            and all(value['automatic_replay'] is False and value['formal_A2_execution_enabled'] is True
                    for value in (inputs,compute,result)),'scientific_input_identity_mismatch')
        unsigned={k:v for k,v in inputs.items() if k!='binding'}
        base.require(hashlib.sha256(json.dumps(unsigned,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
                ==inputs['binding'] and compute['budget']==result['budget'],'scientific_binding_or_budget_mismatch')
        counts=result['budget']['counts']
        base.require(all(type(n) is int and 0<=n<=inputs['limits'][k] for k,n in counts.items()),'scientific_charges_exceed_budget')
        process=read('PROCESS_MANIFEST.json')
        base.require(process['process_archive']==result['process_archive']==files['PROCESS.tar.gz'],
                     'scientific_process_archive_mismatch')
        if compute['status']=='GPU_SCIENTIFIC_COMPUTED_DURABLE_UPLOAD_PENDING':
            base.require(result['status']=='SCOPED_SCIENTIFIC_SHARD_COMPUTED'
                and result['budget']['pending'] is None and result['failure'] is None,'scientific_success_disposition_mismatch')
            with archive.extractfile('PROCESS.tar.gz') as stream:
                fresh=verify_archive(stream,process['files'],inputs,result)
            base.require(fresh==result['native_journal_audit'],'scientific_journal_recomputation_mismatch')
            base.require(compute['new_Y_labels']==len(fresh['branch_outcomes']),'scientific_label_count_mismatch')
        else:
            base.require(compute['status']=='PARTIAL_OR_FAILED_DURABLE_UPLOAD_PENDING'
                and result['status']=='SCOPED_SCIENTIFIC_SHARD_PARTIAL','scientific_partial_disposition_mismatch')


def profile(run_id):
    matched=re.fullmatch(FAMILY+r'_s(0[1-8])',run_id)
    if matched is None:
        raise ValueError('One of eight frozen scientific shards required')
    path=Path(__file__).with_name('ab_a_profile_base.py')
    if not path.exists():
        path=Path(__file__).with_name('a1_ci_transfer.py')
    if hashlib.sha256(path.read_bytes()).hexdigest()!=PROFILE_SHA:
        raise ValueError('Exact cloud transport profile required')
    definition=importlib.util.spec_from_file_location('scoped_scientific_cloud_profile',path)
    module=importlib.util.module_from_spec(definition)
    definition.loader.exec_module(module)
    module.RUN_ID,module.REF=run_id,REF_PREFIX+matched.group(1)
    module.REQUIRED,module.OPTIONAL=REQUIRED,set()
    module.MAX_ARCHIVE_BYTES,module.MAX_MEMBER_BYTES=72*1024**2,68*1024**2
    module.verify_payload=verify_payload
    return module


def load_base(path=None):
    return profile(FAMILY+'_s01').load_base(path)


def parse_spec(raw,base):
    return profile(json.loads(raw)['run_id']).parse_spec(raw,base)


if __name__=='__main__':
    raise SystemExit(profile(json.loads(os.environ['AB_A_TRANSFER_SPEC'])['run_id']).main())
