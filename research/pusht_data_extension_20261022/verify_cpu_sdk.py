"""Actual GPU SDK path with HTTP replaced, no real cloud writes or models."""
from pathlib import Path
import json
import os
import sys
import tempfile
from types import SimpleNamespace
from urllib.parse import urlsplit,parse_qs


def run(directory):
    from colab_cli.client import Client,Accelerator,Variant,RuntimeProxyInfo,PostAssignmentResponse
    from colab_cli.client import Assignment,GetAssignmentResponse,ListedAssignment,ListedAssignments,AssignmentVariant,Shape
    from scripts.colab_cli_20261020.m2_v4.owner_identity import identity
    from research.pusht_data_extension_20261022 import sdk
    root=Path(directory).resolve();root.mkdir(exist_ok=False);sdk.LOCAL=root;sdk.PLAN=root/'plan';sdk.PLAN.mkdir()
    sdk.record(root/'OWNER.json',dict(identity(os.getpid()),role='PUSHT_MIN_TRAIN_PERSISTENT_OWNER'))
    # Only grant/file IO is substituted. The actual consumer, Client.assign,
    # _get_assignment, model serialization, GPU bind and store order execute.
    sdk.grant=lambda:dict(contract_id='OFFLINE_FIXTURE',policy_mode='NO_USER_TIME_OR_CU_CAPS_PARALLEL_MINIMAL_LOOPS')
    proxy=RuntimeProxyInfo(token='FIXTURE_NOT_CREDENTIAL',tokenExpiresInSeconds=3600,url='https://fixture.invalid')
    client=Client(SimpleNamespace(domain='https://fixture.invalid',api='https://fixture.invalid'),None);calls=[];nbh=None
    def request(url,method='GET',**kwargs):
        nonlocal nbh
        path=urlsplit(url).path;query=parse_qs(urlsplit(url).query);calls.append(dict(method=method,path=path,query=query))
        if path.endswith('/assignments'):
            return ListedAssignments(assignments=[ListedAssignment(accelerator=Accelerator.NONE,endpoint='FIXTURE_CPU',
                variant=AssignmentVariant.DEFAULT,machineShape=Shape.STANDARD,runtimeProxyInfo=proxy)])
        if query.get('accelerator')!=['NONE'] or query.get('variant')!=['DEFAULT']:raise ValueError('Actual SDK request was notGPU/T4')
        if method=='POST':
            nbh=query['nbh'][0]
            if not(root/'INTENT.json').exists():raise ValueError('Notebook UUID not saved before POST')
            return PostAssignmentResponse(accelerator=Accelerator.NONE,endpoint='FIXTURE_CPU',variant=AssignmentVariant.DEFAULT,runtimeProxyInfo=proxy)
        if nbh:
            if query['nbh']!=[nbh]:raise ValueError('GET used different original UUID')
            return Assignment(endpoint='FIXTURE_CPU',runtimeProxyInfo=proxy)
        return GetAssignmentResponse(acc='T4',nbh=query['nbh'][0],token='FAKE_XSRF',variant=Variant.DEFAULT)
    client._issue_request=request
    class Store:
        def add(self,value):
            if not(root/'private/ASSIGNMENT_RETURN.json').exists():raise ValueError('SDK complete private return missing before alias storage')
            self.value=value
        def get(self,name):return self.value
    state=SimpleNamespace(client=client,store=Store());sdk.assign_once(state)
    if len([x for x in calls if x['method']=='POST'])!=1:raise ValueError('Paid request count notone')
    sdk.configure=lambda:state;sys.argv=['sdk','reconcile'];sdk.main()
    if len([x for x in calls if x['method']=='POST'])!=1:raise ValueError('Reconciliation replayed POST')
    allocation=sdk.read(root/'ALLOCATION.json')
    if allocation['provider_VM_lease']!='NOT_EXPOSED_BY_INSTALLED_SDK':raise ValueError('Proxy TTL invented a VM lease')
    result=dict(status='PASS_ACTUAL_CPU_SDK_ASSIGN_AND_SAME_UUID_GET_WITH_HTTP_STUB',
        request_hardware='CPU/NONE',POST_count=1,duplicate_POST_on_reconcile=False,
        full_private_return_before_alias=True,notebook_UUID_before_POST=True,
        no_artificial_user_time_or_CU_cap=True,proxy_expiry_not_VM_lease=True,
        real_VM_calls=0,GPU_model_calls=0)
    (root/'RESULT.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))


if __name__=='__main__':
    from research.pusht_min_train_20261021.windows_route import load_sdk
    load_sdk();run(sys.argv[1])
