"""Bind the closed A2 journals to one retrospective Kaggle CPU analysis."""

import base64
import json
import lzma

import operate_cloud_audit as audit
from prepare_capture_projection_cpu import PLANS, pin, original_folder
from prepare_scoped_analysis import CODE, pose_geometry

RUN = 'ab_a_next_a2_commitment_diagnostic_20261117_001'
REF = 'lotus30/doastra-ab-a-a2-motion-diagnostic-20261117-001'
FOLDER = PLANS/'commitment_diagnostic_cpu_001'
REPORT = audit.TASK/'reports/ab_a_next/scoped_analysis_cpu_001'
NAMES = ('a2_commitment_diagnostic.py', 'scoped_pilot_audit.py')


def notebook_code(raw, bundle):
    template = CODE.replace('scoped_pilot_analysis', 'a2_commitment_diagnostic')
    template = template.replace(
        "outputs=['PROBE_RESULT.json','FINAL_ANALYSIS.json','COST_REPORT.json','ROOT_LEDGER.json','SECONDARY_ENDPOINTS.json','FEATURE_LABELS.xz']",
        "outputs=['MECHANISM_RESULT.json','PAIR_DIAGNOSTICS.json']")
    template = template.replace("('PROBE_RESULT.json','FINAL_ANALYSIS.json','COST_REPORT.json')",
                                "('MECHANISM_RESULT.json',)")
    code = template.format(raw=base64.b64encode(raw).decode(), raw_sha=audit.sha(raw),
                           bundle=base64.b64encode(bundle).decode())
    compile(code, 'a2_commitment_diagnostic_notebook', 'exec')
    return code


def prepare():
    if FOLDER.exists():
        raise FileExistsError('Reconcile the already frozen diagnostic')
    protocol = PLANS/'A2_SCOPED_PILOT_PROTOCOL_001.json'
    plan = audit.read(protocol)
    previous = audit.read(REPORT/'VERIFICATION.json')
    if (previous['status'] != 'SCOPED_A2_ANALYSIS_AND_DURABILITY_PASS'
            or previous['predictor_admission'] != 'CURRENT_FULL_PREFIX_LEARNING_VERSION_CLOSED'):
        raise ValueError('The original A2 science and archival closeout must be accepted')
    parents, root_ids = [], []
    for number in range(1, 9):
        evidence = audit.TASK/f'reports/ab_a_next/scoped_pilot_s{number:02d}/VERIFICATION.json'
        verified = audit.read(evidence)
        source = audit.read(PLANS/f'scoped_pilot_s{number:02d}_dispatch002/INPUTS.json')
        if (verified['status'] != 'SCOPED_SCIENTIFIC_SHARD_AND_DURABILITY_PASS'
                or verified['durable']['provider_readback'] != 'FULL_BYTE_SHA256_PASS'
                or verified['compute']['provider_status'] != 'COMPLETE'
                or source['scientific_plan'] != plan or verified['run_id'] != source['run_id']):
            raise ValueError('One original shard has no verified frozen lineage')
        parents.append(dict(shard=number, run_id=verified['run_id'], archive=verified['durable'],
                            binding=source['binding'], compute=verified['compute'], verification=pin(evidence)))
        root_ids.extend(root['root_id'] for root in source['roots'])
    if len(set(root_ids)) != len(root_ids) or len(root_ids) != 32:
        raise ValueError('Expected all 32 distinct roots')
    directory = audit.TASK/'research/ab_a_next'
    sources = [pin(directory/name) for name in NAMES]
    modules = {name:base64.b64encode((directory/name).read_bytes()).decode() for name in NAMES}
    bundle = lzma.compress(json.dumps(modules,separators=(',',':')).encode())
    geometry = pose_geometry()
    brief = pin(PLANS/'A2_COMMITMENT_DIAGNOSTIC_001.md')
    inputs = dict(run_id=RUN, mode='RETROSPECTIVE_COMMAND_AND_BLOCK_POSE_DIAGNOSTIC',
        diagnostic_contract=brief, original_A2_protocol=pin(protocol), original_A2_binding=plan['binding'],
        original_A2_closeout=pin(REPORT/'VERIFICATION.json'), parents=parents, root_ids=root_ids, pose_geometry=geometry,
        source_bundle=dict(name='SOURCES.xz',bytes=len(bundle),sha256=audit.sha(bundle)),
        modules={name:source['sha256'] for name,source in zip(NAMES,sources,strict=True)},
        active_seconds_cap=600, finalization_seconds_cap=120, authority=plan['authority'], automatic_replay=False)
    raw = json.dumps(inputs,separators=(',',':')).encode()
    nb = dict(nbformat=4,nbformat_minor=5,
        metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python')),
        cells=[dict(cell_type='code',id='a2-commitment-diagnostic',metadata={},execution_count=None,outputs=[],
                    source=notebook_code(raw,bundle).splitlines(keepends=True))])
    body = (json.dumps(nb,separators=(',',':'))+'\n').encode()
    worker = pin(directory/'a2_commitment_ci_transfer.py')
    proposal = dict(schema='ab-a-next-commitment-diagnostic-cpu-proposal-v1',run_id=RUN,ref=REF,
        status='PREPARED_NOT_SUBMITTED',execution_enabled=False,is_private=True,
        enable_gpu=False,enable_tpu=False,enable_internet=False,session_timeout_seconds=900,
        dataset_sources=[],kernel_sources=[f"{p['compute']['ref']}/{p['compute']['version']}" for p in parents],
        parser=sources[0],code_pins=[*sources,worker,brief,pin(protocol),pin(REPORT/'VERIFICATION.json'),
            pin(directory/'prepare_scoped_analysis.py'),pin(directory/'prepare_a2_commitment_diagnostic.py')],
        inputs=dict(pins_sha256=audit.sha(raw)),notebook=dict(bytes=len(body),sha256=audit.sha(body)),
        compact_result_names=['MECHANISM_RESULT.json'],host_download_bytes_cap=128*1024,
        transfer_worker=worker['path'],
        transfer_support_files=[dict(pin(directory/'a1_ci_transfer.py'),cloud_name='ab_a_profile_base.py')],
        durable_destination=dict(provider='Google Drive',folder_id=original_folder(),full_byte_readback_required=True),
        native_calls_cap=0,new_Y_labels=0,authority=plan['authority'],automatic_replay=False)
    FOLDER.mkdir()
    (FOLDER/'INPUTS.json').write_bytes(raw)
    (FOLDER/'notebook.ipynb').write_bytes(body)
    audit.write(FOLDER/'PROPOSAL.json',proposal)
    return dict(status=proposal['status'],run_id=RUN,notebook_bytes=len(body),source_archives=len(parents))


if __name__ == '__main__':
    print(json.dumps(prepare(),allow_nan=False))
