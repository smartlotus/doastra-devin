"""Independently repeat scoped root statistics before durable cloud acceptance."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tarfile


RUN='ab_a_next_a2_scoped_analysis_20261116_001'
REF='lotus30/doastra-ab-a-a2-scoped-analysis-20261116-001'
PROBE_RUN='ab_a_next_a2_scoped_analysis_probe_20261116_001'
PROBE_REF='lotus30/doastra-ab-a-a2-scoped-analysis-probe-20261116-001'
PROFILE_SHA='229a853561dd8489bcfecaf03d64beaefbe3c971193a429f9b329d8291accea3'
REQUIRED={'INPUTS.json','COMPUTE.json','MANIFEST.json','scoped_pilot_analysis.py','SOURCES.xz'}
OPTIONAL={'FINAL_ANALYSIS.json','COST_REPORT.json','ROOT_LEDGER.json','SECONDARY_ENDPOINTS.json','FEATURE_LABELS.xz'}


def verify_payload(path,spec,base):
    from scoped_pilot_analysis import gate
    from full_prefix_analysis import summarize
    base.verify_members(path,spec['archive'])
    indexed={r['name']:r for r in spec['archive']['files']}
    with tarfile.open(path,'r:gz') as archive:
        def read(name):
            with archive.extractfile(name) as stream:return json.load(stream)
        inputs,compute=read('INPUTS.json'),read('COMPUTE.json')
        members=read('MANIFEST.json')['files']
        base.require({r['name']:r for r in members}=={k:v for k,v in indexed.items() if k!='MANIFEST.json'}
            and len(members)==len(indexed)-1,'analysis_internal_manifest_mismatch')
        base.require(inputs['run_id']==compute['run_id']==spec['run_id'] and compute['pins_sha256']==indexed['INPUTS.json']['sha256']
            and compute['source_sha256']==indexed['scoped_pilot_analysis.py']['sha256']
            and inputs['source_bundle']==indexed['SOURCES.xz'] and compute['automatic_replay'] is False,
            'analysis_source_identity_mismatch')
        base.require(all(type(compute[k]) is int and compute[k]==0 for k in
            ('native_calls','model_loads','policy_queries','optimizer_updates','new_Y_labels')),
            'analysis_performed_new_scientific_work')
        for name in inputs['modules']:
            source=Path(__file__).with_name(name)
            base.require(hashlib.sha256(source.read_bytes()).hexdigest()==inputs['modules'][name],
                         'independent_analysis_module_identity_mismatch')
        if compute['status']=='CPU_COMPUTED_DURABLE_UPLOAD_PENDING':
            base.require(compute['error'] is None,'analysis_incomplete')
            if spec['run_id']==PROBE_RUN:
                result=read('PROBE_RESULT.json');parent,=inputs['parents'];source,=result['verified_archives']
                base.require(inputs['mode']=='CPU_ANALYSIS_TRANSPORT_QUALIFICATION'
                    and result['status']=='SCOPED_A2_ANALYSIS_INPUT_QUALIFIED'
                    and result['run_id']==PROBE_RUN and result['scientific_plan_binding']==inputs['scientific_plan']['binding']
                    and source['archive']==parent['archive'] and result['head_cuts']==result['cut_feature_packets']==8
                    and result['branch_journals']==24 and result['pair_comparisons']==16
                    and result['post_step_pose_samples']==result['native_journal_charges']['branch_controls']
                    and result['scientific_labels_generated']==0 and result['automatic_replay'] is False,
                    'analysis_real_input_qualification_mismatch')
                return
            base.require(OPTIONAL<=indexed.keys(),'analysis_incomplete')
            result=read('FINAL_ANALYSIS.json');ledger=read('ROOT_LEDGER.json');plan=inputs['scientific_plan']
            repeated=summarize(ledger['root_ids'],ledger['cut_rows'],ledger['branch_rows'],hold_qualified=False,
                               bootstrap=plan['analysis']['bootstrap'])
            repeated_gate=gate(plan,ledger['cut_rows'],ledger['branch_rows'])
            repeated_gate.pop('root_labels')
            base.require(result['statistics']==repeated and result['predictor_admission']==repeated_gate
                and result['scientific_plan_binding']==plan['binding'] and result['planned_roots']==32,
                'independent_root_statistics_or_gate_mismatch')
        else:
            base.require(compute['status']=='PARTIAL_OR_FAILED_DURABLE_UPLOAD_PENDING','analysis_disposition_mismatch')


def profile(run_id=RUN):
    if run_id not in (RUN,PROBE_RUN):raise ValueError('Expected the analysis or its input qualification identity')
    path=Path(__file__).with_name('ab_a_profile_base.py')
    if not path.exists():path=Path(__file__).with_name('a1_ci_transfer.py')
    if hashlib.sha256(path.read_bytes()).hexdigest()!=PROFILE_SHA:raise ValueError('Exact transfer profile required')
    definition=importlib.util.spec_from_file_location('scoped_analysis_cloud_profile',path)
    module=importlib.util.module_from_spec(definition);definition.loader.exec_module(module)
    module.RUN_ID,module.REF=run_id,PROBE_REF if run_id==PROBE_RUN else REF
    module.REQUIRED,module.OPTIONAL=REQUIRED,{'PROBE_RESULT.json'} if run_id==PROBE_RUN else OPTIONAL
    module.verify_payload=verify_payload
    return module


def load_base(path=None):return profile().load_base(path)
def parse_spec(raw,base):return profile(json.loads(raw)['run_id']).parse_spec(raw,base)
if __name__=='__main__':raise SystemExit(profile(json.loads(os.environ['AB_A_TRANSFER_SPEC'])['run_id']).main())
