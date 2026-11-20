"""Freeze all eight prospective native A2 shards before viewing their outcomes."""

import base64
import json
import lzma

import operate_cloud_audit as audit
from prepare_capture_projection_cpu import PLANS, SCOPE, pin, original_folder
from prepare_scoped_throughput import RUNTIME, original_modules
from scoped_pilot_cloud import (FAMILY, REF_PREFIX, ACTIVE_SECONDS, FINALIZATION_SECONDS,
                                LEASE_SECONDS, operation_limits, validate)
from scoped_throughput_cloud import binding, EVIDENCE_CAP


PROTOCOL = PLANS/'A2_SCOPED_PILOT_PROTOCOL_001.json'


BOOTSTRAP = '''from pathlib import Path, PurePosixPath
import base64, hashlib, json, lzma, sys
root = Path('/kaggle/working')
assert Path.cwd().resolve() == root
sys.dont_write_bytecode = True
raw = base64.b64decode({spec!r}, validate=True)
assert hashlib.sha256(raw).hexdigest() == {spec_sha!r}
spec = json.loads(raw)
work = root/spec['run_id']
work.mkdir(exist_ok=False)
source = work/'source'
source.mkdir()
(work/'INPUTS.json').write_bytes(raw)
packed = base64.b64decode({bundle!r}, validate=True)
assert len(packed) == spec['source_bundle']['bytes'] and hashlib.sha256(packed).hexdigest() == spec['source_bundle']['sha256']
(work/'SOURCES.xz').write_bytes(packed)
modules = json.loads(lzma.decompress(packed))
assert modules.keys() == spec['modules'].keys()
for name, value in modules.items():
    relative = PurePosixPath(name)
    assert not relative.is_absolute() and '..' not in relative.parts and '\\\\' not in name
    file = source.joinpath(*relative.parts)
    file.parent.mkdir(parents=True, exist_ok=True)
    body = base64.b64decode(value, validate=True)
    assert hashlib.sha256(body).hexdigest() == spec['modules'][name]
    file.write_bytes(body)
(work/'scoped_throughput_cloud.py').write_bytes((source/'scoped_throughput_cloud.py').read_bytes())
sys.path.insert(0,str(source))
from scoped_pilot_cloud import cloud_job
result = cloud_job(spec,work,source)
print('SCOPED_SCIENTIFIC_A2',result['status'])
'''


def prepare():
    audit.guard()
    plan=audit.read(PROTOCOL)
    if plan['binding']!=binding(plan) or plan['root_count']!=32 or plan['scientific_execution_enabled'] is not False:
        raise ValueError('Exact prospective design must precede runner qualification')
    folders=[PLANS/f'scoped_pilot_s{n:02d}' for n in range(1,9)]
    if any(p.exists() for p in folders):
        raise FileExistsError('Reconcile existing prospective shard freezes; never regenerate after outcomes')
    candidate=audit.read(audit.TASK/'reports/ab_a_next/scoped_candidate_cloud_001/VERIFICATION.json')
    engineering=audit.read(audit.TASK/'reports/ab_a_next/scoped_throughput_cloud_004/VERIFICATION.json')
    if (candidate['archive']!=plan['candidate_archive']
        or engineering['status']!='FULL_HORIZON_BRANCH_TIMING_AND_DURABILITY_VERIFIED'
        or engineering['durable']['provider_readback']!='FULL_BYTE_SHA256_PASS'
        or engineering['budget']['restores']!=6 or engineering['formal_labels']!=0):
        raise ValueError('Closed engineering and outcome-free candidate receipts required')
    precheck=(audit.TASK/'reports/ab_a_next/scoped_candidate_cloud_001/PRECHECK.jsonl').read_bytes()
    if audit.sha(precheck)!=plan['candidate_precheck']['sha256']:
        raise ValueError('Exact compact screening evidence differs')
    rows=[json.loads(line) for line in precheck.splitlines()]
    if sorted(r['candidate_order'] for r in plan['roots'])!=list(range(32)):
        raise ValueError('Unchanged first 32 candidate roots required')
    for r in plan['roots']:
        previous=rows[r['candidate_order']]
        if (r['root_id']!=previous['id'] or r['reset_seed']!=previous['reset_seed']
            or r['native_vector_sha256']!=previous['native_vector_sha256']):
            raise ValueError('Prospective root identity differs')
    runtime=audit.read(RUNTIME/'SPEC.json'); prior=audit.read(RUNTIME/'PREPARED.json')
    modules=original_modules(runtime)
    names=('scoped_throughput_cloud.py','scoped_throughput_worker.py','scoped_throughput_inputs.py',
           'scoped_pilot_cloud.py','scoped_pilot_worker.py','scoped_pilot_audit.py')
    task_sources=audit.TASK/'research/ab_a_next'
    sources=[pin(task_sources/name) for name in names]
    for source in sources:
        modules[(audit.TASK/source['path']).name]=(audit.TASK/source['path']).read_bytes()
    bundle=lzma.compress(json.dumps({name:base64.b64encode(body).decode() for name,body in sorted(modules.items())},
                                  separators=(',',':')).encode())
    worker=pin(task_sources/'scoped_pilot_ci_transfer.py')
    support=[dict(pin(task_sources/'a1_ci_transfer.py'),cloud_name='ab_a_profile_base.py'),
             dict(pin(task_sources/'scoped_pilot_audit.py'),cloud_name='scoped_pilot_audit.py')]
    candidate_source=f"{candidate['compute']['ref']}/{candidate['compute']['version']}"
    engineering_source=f"{engineering['compute']['ref']}/{engineering['compute']['version']}"
    parity_source=prior['kernel_sources'][0]
    results=[]
    for n,folder in enumerate(folders,1):
        run_id=f'{FAMILY}_s{n:02d}'; ref=REF_PREFIX+f'{n:02d}'
        roots=plan['roots'][(n-1)*4:n*4]
        spec={key:runtime[key] for key in ('runtime','input_archive','heads_manifest','processor_pins','head_pins',
                'render_settings','device','render_vendor','action_bounds_m','input_source_contexts')}
        spec.update(run_id=run_id,mode='SCOPED_A2_PILOT',scope_id=plan['scope_id'],shard=n,scientific_plan=plan,
            roots=roots,head_order=[6101,6102],arm_order=plan['arms'],candidate_archive=plan['candidate_archive'],
            candidate_precheck=plan['candidate_precheck'],engineering_qualification=dict(archive=engineering['durable']),
            active_seconds=ACTIVE_SECONDS,finalization_seconds=FINALIZATION_SECONDS,evidence_cap_bytes=EVIDENCE_CAP,
            min_free_bytes=12*1024**3,process_member_cap=384,limits=operation_limits(roots),
            source_bundle=dict(name='SOURCES.xz',bytes=len(bundle),sha256=audit.sha(bundle)),
            modules={name:audit.sha(body) for name,body in modules.items()},formal_A2_execution_enabled=True,
            automatic_replay=False)
        spec['binding']=binding(spec); validate(spec)
        raw=json.dumps(spec,separators=(',',':')).encode()
        code=BOOTSTRAP.format(spec=base64.b64encode(raw).decode(),spec_sha=audit.sha(raw),
                              bundle=base64.b64encode(bundle).decode())
        compile(code,'scoped_pilot_notebook','exec')
        notebook=dict(nbformat=4,nbformat_minor=5,
            metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python')),
            cells=[dict(cell_type='code',id=f'scoped-scientific-{n:02d}',metadata={},execution_count=None,
                        outputs=[],source=code.splitlines(keepends=True))])
        body=(json.dumps(notebook,separators=(',',':'))+'\n').encode()
        value=dict(schema='ab-a-next-scoped-pilot-gpu-proposal-v1',run_id=run_id,ref=ref,
            status='FROZEN_PROSPECTIVE_SHARD_NOT_SUBMITTED',execution_enabled=False,is_private=True,enable_gpu=True,
            enable_tpu=False,enable_internet=False,machine_shape='NvidiaTeslaT4',session_timeout_seconds=LEASE_SECONDS,
            dataset_sources=prior['dataset_sources'],kernel_sources=[candidate_source,parity_source,engineering_source],
            kernel_source_outputs={candidate_source:spec['candidate_archive']['name'],
                parity_source:spec['input_archive']['name'],engineering_source:engineering['durable']['name']},
            parser=sources[0],code_pins=[*sources,worker,pin(PROTOCOL),pin(SCOPE),pin(task_sources/'prepare_scoped_pilot.py'),
                pin(task_sources/'operate_cloud_audit.py'),pin(task_sources/'operate_a1_archive.py'),
                pin(task_sources/'native_publisher_bootstrap.py')],
            inputs=dict(pins_sha256=audit.sha(raw)),notebook=dict(bytes=len(body),sha256=audit.sha(body)),
            compact_result_names=['THROUGHPUT_RESULT.json'],transfer_worker=worker['path'],transfer_support_files=support,
            durable_destination=dict(provider='Google Drive',folder_id=original_folder(),full_byte_readback_required=True),
            host_download_bytes_cap=128*1024,active_seconds_cap=ACTIVE_SECONDS,
            authority=plan['authority'],engineering_only=False,formal_A2_execution_enabled=True,automatic_replay=False)
        folder.mkdir()
        (folder/'INPUTS.json').write_bytes(raw); (folder/'notebook.ipynb').write_bytes(body)
        audit.write(folder/'PROPOSAL.json',value)
        results.append(dict(run_id=run_id,ref=ref,notebook_bytes=len(body),binding=spec['binding']))
    audit.write(PLANS/'A2_SCOPED_PILOT_FREEZE_001.json',dict(status='PROSPECTIVE_SHARDS_FROZEN',
        scientific_plan_binding=plan['binding'],source_bundle_sha256=audit.sha(bundle),runs=results,
        ordered=True,automatic_replay=False,total_session_seconds_cap=8*LEASE_SECONDS,
        qualification='Each shard recomputes already accepted full-horizon native success/timeout journals before any new policy call.'))
    return dict(status='PROSPECTIVE_SHARDS_FROZEN',runs=results,module_count=len(modules))


if __name__=='__main__':
    print(json.dumps(prepare(),allow_nan=False))
