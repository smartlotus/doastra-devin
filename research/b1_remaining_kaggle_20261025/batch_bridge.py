"""Read-only SDK checks for the user-approved finite batch route."""
import argparse
from datetime import datetime, timezone
import json
from .reference_outputs import normalize_ref


def targeted_absence(api, ref, witness):
    """Original own-inventory compatibility; no absolute-absence guarantee."""
    from requests.exceptions import HTTPError
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest,ApiGetKernelSessionStatusRequest
    from .provider_snapshot import sdk_read
    ref=normalize_ref(ref);owned=normalize_ref(witness['ref'])
    def request(cls,name):
        value=cls();value.user_name='lotus30';value.kernel_slug=name.split('/')[1];return value
    # Positive same-account private source read distinguishes inaccessible auth from absence.
    value=sdk_read(api,'get_kernel',request(ApiGetKernelRequest,owned)).to_dict()['metadata']
    if (normalize_ref(value['ref'])!=owned or type(value.get('id')) is not int or value['id']<=0 or value.get('isPrivate') is not True):
        raise ValueError('Authenticated private account witness required')
    token=None;seen=set();refs=set();pages=0
    for _ in range(8):
        response=api.kernels_list_with_response(mine=True,user='lotus30',search=ref.split('/')[1],page_size=100,page_token=token)
        if response is None:raise ValueError('Filtered own inventory unavailable')
        pages+=1
        for row in response.kernels or []:
            current=normalize_ref(row.ref)  # Any redacted/malformed filtered row refuses.
            if current==ref:raise ValueError('Target in filtered inventory; reconcile without another send')
            if current in refs:raise ValueError('Duplicate filtered inventory entry')
            refs.add(current)
        following=response.next_page_token
        if not following:break
        if following in seen:raise ValueError('Repeated filtered inventory cursor')
        seen.add(following);token=following
    else:raise ValueError('Filtered inventory exceeds bounded pages')
    evidence={}
    for method,cls in (('get_kernel',ApiGetKernelRequest),('get_kernel_session_status',ApiGetKernelSessionStatusRequest)):
        try:sdk_read(api,method,request(cls,ref))
        except HTTPError as error:
            status=getattr(error.response,'status_code',None)
            if status not in (403,404):raise
            evidence[method]=dict(http_status=status,target_ref=ref,interpretation='UNKNOWN_PERMISSION_OR_ABSENCE' if status==403 else 'NOT_FOUND')
        else:raise ValueError('Target exists or ambiguous; reconcile without another send')
    return dict(basis='AUTHENTICATED_FILTERED_OWN_INVENTORY_NO_MATCH',
        search=ref.split('/')[1],pages=pages,returned_refs=sorted(refs),absolute_absence_verified=False,save_create_only_guaranteed=False,
        account_witness=dict(ref=owned,id=value['id'],private=True),reads=evidence)


def check(api, ref):
    from .reference_dispatch import index, validate_index, BINDING_SHA, DATASET, ENVIRONMENT, ROOT, read, sha, digest
    packet=ROOT/'.runtime/b1_exposure_screen_20261025/qualification_packet001/BINDING.json'
    if sha(packet)!=BINDING_SHA:raise ValueError('Original input binding changed')
    validate_index(index(api,DATASET),read(packet)['assets'],packet.stat().st_size)
    if not {'manifest.json','linux_requirements.lock'}<=set(index(api,ENVIRONMENT)):
        raise ValueError('Environment index incomplete')
    ref=normalize_ref(ref)
    token=None;seen=set();refs=set();redacted=0;witness=None
    for _ in range(8):
        response=api.kernels_list_with_response(mine=True,user='lotus30',page_size=100,page_token=token)
        if response is None:raise ValueError('Own notebook inventory unavailable')
        for row in response.kernels or []:
            if row.ref=='' and getattr(row,'id',None)==0 and getattr(row,'title',None)=='[Private Notebook]':
                redacted+=1;continue
            current=normalize_ref(row.ref)
            if witness is None:witness=dict(ref=current)
            if current==ref:raise ValueError('Target exists; reconcile without another send')
            if current in refs:raise ValueError('Duplicate inventory entry')
            refs.add(current)
        following=response.next_page_token
        if not following:
            result=dict(target_ref=ref,target_absent=True,inventory_sha256=digest(sorted(refs)),redacted_rows=redacted)
            if redacted:
                if witness is None:raise ValueError('No authenticated inventory witness')
                result['targeted_absence']=targeted_absence(api,ref,witness)
                result.update(basis=result['targeted_absence']['basis'],absence_scope='FILTERED_OWN_INVENTORY',absolute_absence_verified=False)
            return result
        if following in seen:raise ValueError('Repeated inventory cursor')
        seen.add(following);token=following
    raise ValueError('Inventory exceeds bounded pages')


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=('check','observe'));p.add_argument('--ref',required=True)
    a=p.parse_args();ref=normalize_ref(a.ref)
    from research.kaggle_adapter_20261024.account import authenticated_api
    api=authenticated_api()
    if a.action=='check':value=check(api,ref)
    else:
        from .provider_snapshot import snapshot, sdk_read
        value=snapshot(ref)
        q=sdk_read(api,'get_accelerator_quota_statistics').gpu_quota
        value['quota']={key:getattr(q,key).total_seconds() for key in ('time_used','time_reserved','total_time_allowed')}
    value['observed_utc']=datetime.now(timezone.utc).isoformat()
    print(json.dumps(value))


if __name__=='__main__':
    try:main()
    except Exception as error:
        print(json.dumps(dict(error_type=type(error).__name__)))
        raise SystemExit(1)
