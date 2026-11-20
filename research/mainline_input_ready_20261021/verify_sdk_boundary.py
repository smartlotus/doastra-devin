"""Linux production CLI/SDK with a file-backed HTTP stub, never a cloud call."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
from urllib.parse import urlsplit, parse_qs

MODULE='research.mainline_input_ready_20261021.verify_sdk_boundary'


def save(path,value):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(value),encoding='utf8')


def setup(directory, block=False):
    from colab_cli.client import Client, Assignment, PostAssignmentResponse, GetAssignmentResponse
    from colab_cli.client import RuntimeProxyInfo, ListedAssignment, ListedAssignments
    from colab_cli.client import Accelerator, AssignmentVariant, Shape, Variant
    from scripts.colab_cli_20261020.m2_v4 import m2_cli as cli, allocation
    from scripts.colab_cli_20261020 import cli as base
    from scripts.colab_cli_20261020.m2_v4.m2_common import digest, OWNER, SESSION
    import colab_cli.common as common
    d=Path(directory);d.mkdir(parents=True,exist_ok=True)
    from scripts.colab_cli_20261020.m2_v4.owner_identity import identity
    import os
    if not (d/'LAUNCHER_OWNER.json').exists():
        save(d/'LAUNCHER_OWNER.json',dict(identity(os.getpid()),role='M2_PERSISTENT_PREALLOCATION_OWNER'))
    cli.LOCAL=allocation.LOCAL=d;cli.PLAN=allocation.PLAN=d/'plan';cli.PLAN.mkdir(exist_ok=True)
    base.RUNTIME=d/'cli';base.PRIVATE=base.RUNTIME/'private'
    contract=dict(schema='OFFLINE_TRANSPORT_STUB_FIXTURE',owner_thread=OWNER,
        maximum_lease_seconds=300,maximum_shared_account_decrease_cu=2,
        latest_allocation_epoch=time.time()+60,original_hard_deadline=time.time()+600,
        source_sha256={},capacity=dict(provider_required_free_bytes=1))
    if (cli.PLAN/'EXECUTION_CONTRACT.json').exists():
        contract=json.loads((cli.PLAN/'EXECUTION_CONTRACT.json').read_text())
    else:
        contract['contract_id']=digest(contract);save(cli.PLAN/'EXECUTION_CONTRACT.json',contract)
        save(cli.PLAN/'PUBLIC_TICKET.json',dict(status='LAUNCH_ADMITTED_TO_ORIGINAL_OWNER',
            task_id='M2_COLLECT',owner_thread=OWNER,contract_id=contract['contract_id'],
            maximum_cpu_assignments=1,maximum_gpu_assignments=0,maximum_lease_seconds=300,
            maximum_shared_account_decrease_cu=2,allocation_authorization_expires_wall=time.time()+60,
            provider_quota_admitted=True,provider_quota_evidence_ref='OFFLINE_STUB_ONLY',provider_available_bytes=1))
        save(d/'ALLOCATION_REQUEST.json',dict(contract_id=contract['contract_id'],offline_only=True))
    proxy=RuntimeProxyInfo(token='SYNTHETIC_NOT_A_CREDENTIAL',tokenExpiresInSeconds=3600,
                           url='https://fixture.invalid')
    client=Client(SimpleNamespace(domain='https://fixture.invalid',api='https://fixture.invalid'),None)
    def issue(url,method='GET',**kwargs):
        route=urlsplit(url);values=parse_qs(route.query)
        with (d/'HTTP_STUB_CALLS.jsonl').open('a') as log:
            log.write(json.dumps(dict(method=method,path=route.path,nbh=values.get('nbh')))+'\n')
        if route.path.endswith('/assignments'):
            return ListedAssignments(assignments=[ListedAssignment(accelerator=Accelerator.NONE,
                endpoint='OFFLINE_FIXTURE_CPU',variant=AssignmentVariant.DEFAULT,
                machineShape=Shape.STANDARD,runtimeProxyInfo=proxy)])
        if not route.path.endswith('/assign'):raise RuntimeError('Unexpected SDK HTTP call refused')
        if method=='GET':
            if (d/'FAKE_SERVER_CREATED.json').exists():
                prior=json.loads((d/'FAKE_SERVER_CREATED.json').read_text())
                if prior['nbh']!=values['nbh'][0]:raise RuntimeError('SDK GET used different notebook UUID')
                return Assignment(endpoint='OFFLINE_FIXTURE_CPU',runtimeProxyInfo=proxy)
            return GetAssignmentResponse(acc='NONE',nbh=values['nbh'][0],token='FIXTURE_XSRF',variant=Variant.DEFAULT)
        if method!='POST':raise RuntimeError('Unexpected HTTP verb')
        intent=json.loads((d/'allocation_intent/INTENT.json').read_text())
        save(d/'FAKE_SERVER_CREATED.json',dict(nbh=values['nbh'][0],intent_uuid=intent['notebook_uuid']))
        if block:
            while True:time.sleep(.05)  # Parent interrupts this retained test child before SDK return.
        return PostAssignmentResponse(endpoint='OFFLINE_FIXTURE_CPU',runtimeProxyInfo=proxy,
                                      accelerator=Accelerator.NONE,variant=AssignmentVariant.DEFAULT)
    client._issue_request=issue
    class Store:
        def get(self,name):return None
        def add(self,value):save(d/'private/ACTUAL_SESSION_STATE_MODEL.json',value.model_dump(mode='json'))
    common.state=SimpleNamespace(client=client,store=Store())
    return cli


def run(directory):
    directory=Path(directory).resolve();directory.mkdir(parents=True,exist_ok=True)
    interrupted=directory/'interrupted'
    child=subprocess.Popen([sys.executable,'-B','-m',MODULE,'child','--directory',str(interrupted)],
                           stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,start_new_session=True)
    try:
        until=time.monotonic()+20
        while not (interrupted/'FAKE_SERVER_CREATED.json').exists():
            if child.poll() is not None or time.monotonic()>until:
                error=child.stderr.read().decode();save(directory/'FAILED_CHILD.json',dict(error=error));raise RuntimeError('Production SDK did not reach retained pre-return boundary: '+error[-1400:])
            time.sleep(.02)
        child.terminate();child.wait(timeout=5)
    finally:
        if child.poll() is None:child.kill();child.wait(timeout=5)
        child.stderr.close()
    if (interrupted/'allocation_intent/private/ASSIGNMENT_RETURN.json').exists():
        raise RuntimeError('Intended pre-return interruption did not occur')
    intent=json.loads((interrupted/'allocation_intent/INTENT.json').read_text())
    cli=setup(interrupted);sys.argv=['m2-cli','reconcile-request'];cli.main()
    receipts=list((interrupted/'allocation_intent').glob('GET_*/RECEIPT.json'))
    receipt=json.loads(receipts[0].read_text())
    calls=[json.loads(x) for x in (interrupted/'HTTP_STUB_CALLS.jsonl').read_text().splitlines()]
    if (sum(c['method']=='POST' for c in calls)!=1 or calls[-1]['method']!='GET'
            or receipt['notebook_uuid']!=intent['notebook_uuid']
            or receipt['original_hard_deadline']!=intent['hard_deadline']
            or receipt['endpoint']!='OFFLINE_FIXTURE_CPU' or receipt['binding_performed']):
        raise RuntimeError('Same-request GET-only recovery or original lease binding failed')
    complete=directory/'completed'
    p=subprocess.run([sys.executable,'-B','-m',MODULE,'complete','--directory',str(complete)],
                     capture_output=True,text=True,timeout=20)
    if p.returncode:raise RuntimeError('Actual SDK return/bind path failed: '+p.stderr[-1000:])
    if not (complete/'allocation_intent/BOUND.json').exists():raise RuntimeError('Bound receipt missing')
    public=(complete/'allocation_intent/ASSIGNMENT_RETURN_RECEIPT.json').read_text()
    if 'SYNTHETIC_NOT_A_CREDENTIAL' in public:raise RuntimeError('Private response leaked to public receipt')
    stale=directory/'stale_owner';cli=setup(stale)
    owner=json.loads((stale/'LAUNCHER_OWNER.json').read_text());owner['startticks']='0'
    save(stale/'LAUNCHER_OWNER.json',owner);sys.argv=['m2-cli','new','-s',cli.SESSION]
    try:cli.main()
    except ValueError:pass
    else:raise RuntimeError('Stale launcher identity was allowed to request allocation')
    if (stale/'HTTP_STUB_CALLS.jsonl').exists() or (stale/'allocation_intent/INTENT.json').exists():
        raise RuntimeError('Stale owner reached SDK/intent')
    result=dict(status='PASS_REAL_LINUX_CLI_AND_OFFICIAL_SDK_WITH_HTTP_STUB',
        interrupted_child_exit=child.returncode,original_uuid_saved_before_SDK=True,
        interrupted_before_SDK_return=True,recovery_HTTP_methods=[x['method'] for x in calls],
        same_UUID=True,original_hard_deadline_preserved=True,implicit_recovery_bind=False,
        actual_SDK_model_return_and_session_bind=True,paid_VM_calls=0,transport='FILE_BACKED_HTTP_STUB',
        stale_owner_rejected_before_API=True,
        native_calls=0,GPU_calls=0,model_imports=sorted(x for x in ('torch','mujoco') if x in sys.modules))
    save(directory/'RESULT.json',result);print(json.dumps(result))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['run','child','complete'])
    parser.add_argument('--directory',type=Path,required=True);args=parser.parse_args()
    if args.mode=='run':run(args.directory)
    else:
        cli=setup(args.directory,block=args.mode=='child')
        sys.argv=['m2-cli','new','-s',cli.SESSION];cli.main()


if __name__=='__main__':main()
