"""Verify the retrospective diagnostic and reuse the qualified private publisher."""

from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import tarfile

RUN = 'ab_a_next_a2_commitment_diagnostic_20261117_001'
REF = 'lotus30/doastra-ab-a-a2-motion-diagnostic-20261117-001'
PROFILE_SHA = '229a853561dd8489bcfecaf03d64beaefbe3c971193a429f9b329d8291accea3'
REQUIRED = {'INPUTS.json','COMPUTE.json','MANIFEST.json','a2_commitment_diagnostic.py','SOURCES.xz'}
OPTIONAL = {'MECHANISM_RESULT.json','PAIR_DIAGNOSTICS.json'}


def verify_payload(path,spec,base):
    base.verify_members(path,spec['archive'])
    indexed = {row['name']:row for row in spec['archive']['files']}
    with tarfile.open(path,'r:gz') as archive:
        def read(name):
            with archive.extractfile(name) as stream:
                return json.load(stream)
        inputs, compute = read('INPUTS.json'), read('COMPUTE.json')
        members = read('MANIFEST.json')['files']
        base.require(len(members)==len(indexed)-1
            and {r['name']:r for r in members}=={k:v for k,v in indexed.items() if k!='MANIFEST.json'},
            'diagnostic_internal_manifest_mismatch')
        base.require(inputs['run_id']==compute['run_id']==spec['run_id']==RUN
            and compute['pins_sha256']==indexed['INPUTS.json']['sha256']
            and compute['source_sha256']==indexed['a2_commitment_diagnostic.py']['sha256']
            and inputs['source_bundle']==indexed['SOURCES.xz'] and compute['automatic_replay'] is False,
            'diagnostic_binding_mismatch')
        base.require(all(type(compute[k]) is int and compute[k]==0 for k in
            ('native_calls','model_loads','policy_queries','optimizer_updates','new_Y_labels')),
            'diagnostic_prohibited_scientific_work')
        if compute['status']=='PARTIAL_OR_FAILED_DURABLE_UPLOAD_PENDING':
            base.require(compute['error'] is not None, 'diagnostic_missing_error')
            return
        base.require(compute['status']=='CPU_COMPUTED_DURABLE_UPLOAD_PENDING' and compute['error'] is None
            and compute['completed_sources']==[parent['run_id'] for parent in inputs['parents']]
            and OPTIONAL<=indexed.keys(), 'diagnostic_source_inventory_mismatch')
        result, rows = read('MECHANISM_RESULT.json'), read('PAIR_DIAGNOSTICS.json')
        base.require(result['status']=='A2_COMMITMENT_DIAGNOSTIC_COMPLETE' and result['run_id']==RUN
            and len({(row['root_id'],row['head']) for row in rows})==len(rows)==64
            and list(dict.fromkeys(row['root_id'] for row in rows))==inputs['root_ids']
            and Counter(row['cut_status'] for row in rows)==result['cut_dispositions']
            and sum(len(row['comparisons']) for row in rows)==86
            and result['observed_branch_journals']==129, 'diagnostic_denominator_mismatch')
        for comparator, summary in result['all_strata'].items():
            matches = [p for row in rows for p in row['comparisons'] if p['comparator']==comparator]
            six = [p for p in matches if p['shared_controls_up_to_48']>=6]
            above = [p for p in six if any(delta>=1. for delta in p['delivered_command_gaps_mm'])]
            response = [p for p in above
                        if p['max_block_gaps_first_6'][0]>=1. or p['max_block_gaps_first_6'][1]>=1.]
            base.require(len(matches)==summary['matched_heads']==43
                and Counter('/'.join(p['statuses']) for p in matches)==summary['outcome_pairs']
                and len(above)==summary['resolutions']['1.0']['delivered_above_resolution']['heads']
                and len(response)==summary['resolutions']['1.0']['peak_block_gap_above_resolution']['heads'],
                'diagnostic_aggregation_mismatch')


def profile():
    path = Path(__file__).with_name('ab_a_profile_base.py')
    if not path.exists():
        path = Path(__file__).with_name('a1_ci_transfer.py')
    if hashlib.sha256(path.read_bytes()).hexdigest()!=PROFILE_SHA:
        raise ValueError('Exact prior transfer profile required')
    definition = importlib.util.spec_from_file_location('a2_commitment_profile',path)
    module = importlib.util.module_from_spec(definition)
    definition.loader.exec_module(module)
    module.RUN_ID, module.REF = RUN, REF
    module.REQUIRED, module.OPTIONAL = REQUIRED, OPTIONAL
    module.verify_payload = verify_payload
    return module


def load_base(path=None):
    return profile().load_base(path)


def parse_spec(raw,base):
    return profile().parse_spec(raw,base)


if __name__=='__main__':
    raise SystemExit(profile().main())
