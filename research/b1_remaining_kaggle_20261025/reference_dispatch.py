"""One-attempt SDK boundary for the exact mounted-reference001 probe.

The CLI is read-only preflight. dispatch() requires an external, currently
working stop-route verifier; that controller is not implemented here. No
declaration or prior cancellation receipt supplies that live capability.
"""
import argparse
from contextlib import contextmanager
from datetime import datetime,timezone
import hashlib
import json
import math
from pathlib import Path

from research.pusht_formal_act_20261024.portable_unit.manifest import atomic,read,sha,digest
from research.b1_exposure_screen_20261025.submit_qualification import (
    DATASET,ENVIRONMENT,BINDING_SHA,index,validate_index)
from .dataset_transport import validate,metadata,indexed_files
from .reference_outputs import normalize_ref

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'.runtime/b1_remaining_kaggle_20261025/mounted_reference001'
OPERATION=BASE/'submission'
SLUG='lotus30/doastra-b1-mounted-reference-qualification001'
TITLE='Doastra B1 Mounted Reference Qualification001'
SCOPE='B1_SEGMENT003_MOUNTED_REFERENCE_QUAL001'
NOTEBOOK_SHA='2936225fa7a73520fb0d852a0ff7039989785a2086ab41b7a08265b34ac1eff3'
PREPARED_SHA='8972970115ed19b85dde23fec616acfc044e679b82d9fa77e215fe3558465cc4'


def inputs():
    prepared=BASE/'prepared';packet=BASE/'packet';transport=BASE/'operation'
    if sha(prepared/'BINDING.json')!=PREPARED_SHA or sha(prepared/'notebook.ipynb')!=NOTEBOOK_SHA:
        raise ValueError('Exact frozen mounted-reference source required')
    binding=read(prepared/'BINDING.json');package=validate(packet);receipt=read(transport/'READBACK.json')
    expected=dict(package['files'],**{'PACKET.json':dict(bytes=(packet/'PACKET.json').stat().st_size,
        sha256=sha(packet/'PACKET.json'))})
    if (binding['scope']!=SCOPE or package['scope']!=SCOPE or package['role']!='QUALIFIED_REFERENCE_ONLY'
            or package['packet_id']!=binding['packet_id'] or package['dataset_ref']!=binding['dataset_ref']
            or receipt['status']!='PRIVATE_VERSION1_INDEX_AND_BYTES_VERIFIED'
            or receipt['dataset_ref']!=package['dataset_ref']+'/1' or receipt['private'] is not True
            or receipt['packet_id']!=package['packet_id'] or receipt['files']!=expected
            or receipt['packet_sha256']!=sha(packet/'PACKET.json')):
        raise ValueError('Exact qualified reference transport required')
    for name,record in expected.items():
        p=transport/'readback'/name
        if p.stat().st_size!=record['bytes'] or sha(p)!=record['sha256']:
            raise ValueError('Retained provider readback differs')
    return binding,package


def target_absent(api):
    """Use the authenticated own-notebook inventory; GET403 is not absence."""
    token=None;seen=set();refs=set()
    for unused in range(8):
        response=api.kernels_list_with_response(mine=True,user='lotus30',page_size=100,page_token=token)
        if response is None:raise ValueError('Own notebook inventory unavailable')
        for row in response.kernels or []:
            ref=normalize_ref(row.ref)
            if ref==SLUG:raise ValueError('Target notebook already exists; reconcile only')
            if ref in refs:raise ValueError('Own notebook inventory changed or repeated')
            refs.add(ref)
        following=response.next_page_token
        if not following:return dict(own_notebook_count=len(refs),inventory_sha256=digest(sorted(refs)),target_absent=True)
        if following in seen:raise ValueError('Repeated own notebook cursor')
        seen.add(following);token=following
    raise ValueError('Own notebook inventory exceeds bounded scope')


def preflight(api):
    binding,package=inputs()
    packet=ROOT/'.runtime/b1_exposure_screen_20261025/qualification_packet001/BINDING.json'
    if sha(packet)!=BINDING_SHA:raise ValueError('Original data/environment binding differs')
    validate_index(index(api,DATASET),read(packet)['assets'],packet.stat().st_size)
    if not {'manifest.json','linux_requirements.lock'}<=set(index(api,ENVIRONMENT)):
        raise ValueError('Original environment not indexed')
    if metadata(api,package['dataset_ref'])!=dict(private=True,version=1):
        raise ValueError('Reference dataset version/privacy changed')
    receipt=read(BASE/'operation/READBACK.json')
    if indexed_files(api,package['dataset_ref']+'/1')!={k:v['bytes'] for k,v in receipt['files'].items()}:
        raise ValueError('Reference index differs from full-byte readback')
    inventory=target_absent(api)
    with api.build_kaggle_client() as client:
        service=client.kernels.kernels_api_client
        q=service.get_accelerator_quota_statistics().gpu_quota
    quota={key:getattr(q,key).total_seconds() for key in ('time_used','time_reserved','total_time_allowed')}
    if (any(not math.isfinite(v) or v<0 for v in quota.values())
            or quota['total_time_allowed']-quota['time_used']-quota['time_reserved']<2400):
        raise ValueError('Insufficient free quota for exact2400s engineering probe')
    return dict(scope=SCOPE,ref=SLUG,notebook_sha256=NOTEBOOK_SHA,
        target_runtime_revision_sha256=binding['target_runtime_revision_sha256'],
        packet_id=package['packet_id'],reference_dataset=package['dataset_ref']+'/1',
        quota_seconds=quota,target_inventory=inventory,provider_seconds=2400,release_reserve_seconds=30,
        policy_constructions=1,validation_calls=1,optimizer_calls=0,formal_updates=0,native_calls=0,
        automatic_replay=False,formal_campaign_admitted=False,
        status='INPUTS_AND_PROBE_QUOTA_CHECKED_STOP_ROUTE_STILL_REQUIRED')


def request():
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest,KernelExecutionType
    inputs()
    value=ApiSaveKernelRequest();value.slug=SLUG;value.new_title=TITLE
    value.text=(BASE/'prepared/notebook.ipynb').read_bytes().decode('utf-8')
    if hashlib.sha256(value.text.encode('utf-8')).hexdigest()!=NOTEBOOK_SHA:
        raise ValueError('SDK source text encoding differs')
    value.language='python';value.kernel_type='notebook';value.is_private=True
    value.enable_gpu=True;value.enable_tpu=False;value.enable_internet=False
    value.dataset_data_sources=[DATASET,ENVIRONMENT,read(BASE/'packet/PACKET.json')['dataset_ref']+'/1']
    value.kernel_data_sources=[];value.session_timeout_seconds=2400;value.machine_shape='NvidiaTeslaT4'
    value.kernel_execution_type=KernelExecutionType.SAVE_AND_RUN_ALL
    return value


@contextmanager
def single_save_transport(client):
    """Bound only this fresh SDK client's SaveKernel HTTP send, not global requests."""
    http=client.http_client();session=http._session
    if session is None:raise ValueError('Entered SDK client required')
    if http._verbose:raise ValueError('Verbose HTTP output forbidden')
    expected=http._get_request_url('kernels.KernelsApiService','SaveKernel')
    for adapter in session.adapters.values():
        if adapter.max_retries.total not in (0,False):raise ValueError('HTTP retries must be disabled')
    original=session.send;sent=False
    def send(prepared,**settings):
        nonlocal sent
        if sent or prepared.method!='POST' or prepared.url!=expected:
            raise ValueError('Exactly one SaveKernel HTTP send allowed')
        sent=True
        settings.update(allow_redirects=False,timeout=(15,90))
        response=original(prepared,**settings)
        if 300<=response.status_code<400:raise RuntimeError('Redirect refused; reconcile unknown save')
        return response
    session.send=send
    try:yield
    finally:session.send=original


def dispatch(api,verify_stop_route=None):
    """Internal boundary, not admission: caller must supply live stop integration.

No launch command is exposed until that integration has been exercised. The
callback must actually check its current control connection and raise if absent;
its returned observation is retained, not treated as resource-release evidence.
"""
    if not callable(verify_stop_route):raise ValueError('Live stop controller required; dispatch disabled')
    if OPERATION.exists():raise FileExistsError('Canonical attempt exists; reconcile only, no replay')
    checked=preflight(api);req=request()
    route=verify_stop_route(SLUG,NOTEBOOK_SHA)
    if not isinstance(route,dict) or not route:raise ValueError('Live stop observation required')
    # Exclusive canonical directory prevents switching output folders to resend.
    OPERATION.mkdir(parents=True,exist_ok=False)
    atomic(OPERATION/'INTENT.json',dict(checked,stop_observation=route,
        observed_utc=datetime.now(timezone.utc).isoformat()))
    atomic(OPERATION/'SAVE_ATTEMPT.json',dict(ref=SLUG,automatic_replay=False,
        notebook_sha256=NOTEBOOK_SHA,observed_utc=datetime.now(timezone.utc).isoformat()))
    try:
        with api.build_kaggle_client() as client, single_save_transport(client):
            raw=client.kernels.kernels_api_client.save_kernel(req).to_dict()
        atomic(OPERATION/'SAVE_RESPONSE.json',raw)
        if (type(raw.get('kernelId')) is not int or raw['kernelId']<=0
                or type(raw.get('versionNumber')) is not int or raw['versionNumber']!=1
                or normalize_ref(raw.get('ref'))!=SLUG):
            raise ValueError('Unexpected provider response; reconcile exact saved response')
        result=dict(status='SUBMITTED_SOURCE_UNVERIFIED',kernelId=raw['kernelId'],versionNumber=1,ref=raw['ref'],
            resource_release_verified=False,formal_campaign_admitted=False)
        atomic(OPERATION/'SUBMISSION.json',result);return result
    except BaseException as error:
        atomic(OPERATION/'ERROR.json',dict(status='UNKNOWN_RECONCILE_NO_RETRY',error_type=type(error).__name__))
        raise


def main():
    p=argparse.ArgumentParser(description='Read-only mounted-reference preflight; no launch command')
    p.add_argument('action',choices=['check']);p.parse_args()
    from research.kaggle_adapter_20261024.account import authenticated_api
    try:print(json.dumps(preflight(authenticated_api())))
    except Exception as error:
        print(json.dumps(dict(status='PREFLIGHT_FAILED_NO_SUBMISSION',error_type=type(error).__name__)))
        raise SystemExit(1)


if __name__=='__main__':main()
