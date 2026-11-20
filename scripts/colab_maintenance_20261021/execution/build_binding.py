"""Freeze only the exact case/controller closure and explicit provider references."""
import argparse
import json
from pathlib import Path
import sys
from case_binding import read,sha,write,validate

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
D=ROOT/'webhelp/doastraforgpt_round2_colab_20261020/doastraforgpt_round2_colab_20261020/05_colab_deployment'


def linux(path):
    value=str(Path(path).resolve()).replace('\\','/')
    return '/mnt/'+value[0].lower()+value[2:] if len(value)>1 and value[1]==':' else value


def build(case_path,references,access_path,attempt_dir,output):
    case=read(case_path);validate(case,case['owner_thread']);line=case['namespace_request']
    refs=read(references)
    # references JSON is a simple named map of actual provider full-SHA receipts.
    for name,frozen in [('package',case['package']),('environment',case['environment'])]+[
            (k,v) for k,v in case.get('external_assets',{}).items() if isinstance(v,dict) and 'path' in v]:
        actual=refs[name]
        if not actual.get('file_id') or any(actual[k]!=frozen[k] for k in ('sha256','bytes')):
            raise ValueError('Actual provider reference absent/differs: '+name)
    transport=D/'drive_transport_20261021/drive_transport_models_v2.py'
    namespace=D/('drive_transport_20261021/qualification/model_namespaces_v2/namespace-'+line+'.json')
    transaction=D/'drive_common_20261021/allocation_transaction.py'
    closure=[*[HERE/name for name in ('case_binding.py','cloud_case.py','controller.py','build_binding.py','Launch_Case.ps1')],ROOT/'scripts/colab_maintenance_20261021/runtime/lifecycle.py',
        ROOT/'scripts/colab_maintenance_20261021/runtime/capture.py',
        ROOT/'scripts/colab_cli_20261020/allocation_intent.py',
        ROOT/'scripts/colab_cli_20261020/m2_v4/owner_identity.py',transport,namespace,transaction]
    binding=dict(schema='doastra.finite_case.execution_binding.v1',owner_thread=case['owner_thread'],
        case_path=linux(case_path),case_sha256=sha(case_path),contract_path=linux(ROOT/case['contract_path']),
        namespace_path=linux(namespace),transport_path=transport.relative_to(ROOT).as_posix(),
        allocation_transaction_path=transaction.relative_to(ROOT).as_posix(),
        references=refs,access_path=linux(access_path),initial_access_safety_seconds=900,
        sdk_auth_seed=linux(ROOT/'.runtime/colab_cli_20261020/private/token.json'),
        attempt_dir=linux(attempt_dir),alias=line+'-'+case['case_id'][:16],
        remote_prefix='/content/'+line+'_'+case['case_id'][:16],
        remote_work='/content/'+line+'_'+case['case_id'][:16]+'_work',
        source_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in closure})
    write(output,binding)
    return dict(binding_path=str(output),binding_sha256=sha(output),
        ticket_status={'act_time':'ACT_TIME_MIN_SERVING_ADMITTED','mx01':'MX01_MIN_TRAIN_ADMITTED'}[line],
        status='IMMUTABLE_BINDING_CREATED_PUBLIC_TICKET_REQUIRED_NO_VM')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--case',required=True);p.add_argument('--references',required=True)
    p.add_argument('--access',required=True);p.add_argument('--attempt',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();print(json.dumps(build(a.case,a.references,a.access,a.attempt,a.output)))
