"""One separately budgeted metadata-only recovery after ACT036 pre-cell failure.

Root invokes this module; imports do not read private state or contact providers.
No dataset publication, credential acquisition, original Save replay or resume.
"""
import argparse
import copy
import json
import math
import os
from pathlib import Path
import time
from research.act_continuation_20261027.execution036 import root as old
from research.act_continuation_20261027.execution036 import observe as observer

ROOT=old.ROOT
BASE=ROOT/'.runtime/act_recovery037'
REF='lotus30/act-source-imitation019-recovery037'
RESULT=ROOT/'reports/project_status_20261028/act_execution036/ACTUAL_RESULT036.json'
RESULT_SHA='b52091582793ca74df89120323c840531e0f16aab4a24887331802d5162bec63'
OLD_START=1793182759.9957712
EXPIRY=1793185969.11437
KERNELSPEC=dict(name='python3',language='python',display_name='Python 3')


def repair(notebook):
    result=copy.deepcopy(notebook)
    if 'kernelspec' in result['metadata']:raise ValueError('Original missing-kernelspec notebook required')
    result['metadata']['kernelspec']=dict(KERNELSPEC)
    return result


def budget(now):
    if not math.isfinite(now) or now<1793183237.2288775:raise ValueError('Post-terminal current clock required')
    return dict(kind='SEPARATE_OPERATIONAL_RECOVERY_NOT_RENEWAL',
        authority='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016',
        predecessor=dict(ref='lotus30/act-source-imitation019-fixed-384-forwards',kernel_id=141322492,version=1,
            submitted_at_epoch=OLD_START,total_seconds=2400,original_deadline_epoch=OLD_START+2400,
            original_remaining_seconds=max(0,OLD_START+2400-now),
            full_setup_inference_closeout_fits_original_remaining=False,
            measured_forwards=0,precell_failure=True,original_failed_terminal_retained=True,
            terminal_observed_epoch=1793183237.2288775,
            submission_to_terminal_observation_seconds=1793183237.2288775-OLD_START,
            account_time_used_before_seconds=38643.699,account_time_used_after_seconds=38663.626,
            account_delta_seconds=19.927,isolated_session_billing_claimed=False),
        recovery=dict(total_seconds=2400,setup_seconds=900,inference_seconds=900,closeout_seconds=600,
            max_save_attempts=1,max_forwards=384,scientific_scope='Original01996anchors4models',
            not_additional_science_exposure=True,automatic_retry=False,purchase=False),
        cumulative_declared_host_caps_seconds=4800,observed_at_epoch=now)


def predecessor():
    if old.sha(RESULT)!=RESULT_SHA:raise ValueError('Original public terminal evidence changed')
    result=old.read(RESULT)
    if result['measured_forwards']!=0 or result['failure_stage']!='Before executing any notebook cell' or result['provider_terminal']['provider']['status']!='ERROR':
        raise ValueError('Zero-forward pre-cell failure required')
    if (ROOT/'STOP').exists() or (BASE/'STOP').exists():raise RuntimeError('STOP_REQUESTED')
    stage=old.check(require_live=True)
    submission,notebook=observer.reconciled(old.BASE)
    if (submission['kernelId'],submission['versionNumber'])!=(141322492,1):raise ValueError('Original036 identity')
    clock=old.read(old.BASE/'submission/DISPATCH_CLOCK.json')
    if clock!=dict(submitted_at_epoch=OLD_START,total_seconds=2400):raise ValueError('Original clock differs')
    files={k:v for k,v in stage['files'].items() if k!='dataset-metadata.json'}
    if old.read(old.BASE/'source-publication/READBACK.json')!=dict(ref=old.INPUT+'/1',files=files,full_byte_readback_verified=True,private=True):
        raise ValueError('Original full-byte source receipt required')
    access=old.read(old.READBACK)
    public=old.read(ROOT/'reports/project_status_20261028/act_execution036/ROOT_ACCESS_READBACK.json')['act_access_readback']
    if access!=public or access['expires_at_epoch']!=EXPIRY:raise ValueError('Original access receipt differs')
    return notebook


def prepare():
    notebook=predecessor()
    from scripts.colab_maintenance_20261021.runtime.capture import protect
    BASE.mkdir(parents=True,exist_ok=False);protect(BASE)
    old.save(BASE/'notebook.ipynb',repair(notebook))
    plan=budget(time.time());plan['notebook_sha256']=old.sha(BASE/'notebook.ipynb')
    plan['original_notebook_sha256']=old.sha(old.BASE/'rendered/act019_cloud026.ipynb')
    plan['actual_result036_sha256']=RESULT_SHA
    plan['datasets']=[old.INPUT+'/1',old.ACCESS+'/1',old.ENVIRONMENT]
    old.save(BASE/'PLAN.json',plan)
    return dict(status='PREPARED_NEW_OPERATIONAL_BUDGET_NOT_SUBMITTED',ref=REF,plan=str(BASE/'PLAN.json'))


def fields():
    notebook=predecessor();plan=old.read(BASE/'PLAN.json')
    expected=budget(plan['observed_at_epoch'])
    for key,value in expected.items():
        if plan.get(key)!=value:raise ValueError('Frozen operational budget changed')
    if old.sha(BASE/'notebook.ipynb')!=plan['notebook_sha256'] or old.read(BASE/'notebook.ipynb')!=repair(notebook):
        raise ValueError('Only kernelspec metadata repair allowed')
    inputs=[old.INPUT+'/1',old.ACCESS+'/1',old.ENVIRONMENT]
    if plan['datasets']!=inputs or plan['actual_result036_sha256']!=RESULT_SHA or plan['original_notebook_sha256']!=old.sha(old.BASE/'rendered/act019_cloud026.ipynb'):
        raise ValueError('Frozen predecessor/source identities changed')
    return dict(slug=REF,new_title=REF.split('/')[1],text=(BASE/'notebook.ipynb').read_text(),
        language='python',kernel_type='notebook',is_private=True,enable_gpu=True,enable_tpu=False,
        enable_internet=True,dataset_data_sources=inputs,session_timeout_seconds=2400,machine_shape='NvidiaTeslaT4')


def submit(api):
    operation=BASE/'submission'
    if operation.exists():raise FileExistsError('Recovery037 already attempted; reconcile only')
    request=fields()
    from research.can_kaggle_20261026.dispatch032.provider_compat import absent,single_save_transport
    from research.b1_remaining_kaggle_20261025.dataset_transport import metadata
    from research.b1_objective017_deployment.request import sdk_request
    from research.kaggle_adapter_20261024.resource_policy import build_policy,validate_policy
    policy=build_policy(REF.split('/')[1],purpose='Metadata-only ACT019 recovery after zero-forward pre-cell failure',
        lease_seconds=2400,shutdown_reserve_seconds=600,max_total_wall_seconds=2400)
    if validate_policy(policy):raise ValueError('Finite recovery policy invalid')
    for ref in request['dataset_data_sources']:
        if metadata(api,ref[:-2])!=dict(private=True,version=1):raise ValueError('Original privatev1 changed')
    with api.build_kaggle_client() as client:
        q=client.kernels.kernels_api_client.get_accelerator_quota_statistics().gpu_quota
    times=[getattr(q,key).total_seconds() for key in ('total_time_allowed','time_used','time_reserved')]
    if any(not math.isfinite(t) or t<0 for t in times) or times[0]-times[1]-times[2]<2400:raise ValueError('Existing quota insufficient')
    absent(api,'kernel',REF);fields()
    operation.mkdir(exist_ok=False)
    old.save(operation/'INTENT.json',dict(ref=REF,version=1,plan_sha256=old.sha(BASE/'PLAN.json'),notebook_sha256=old.sha(BASE/'notebook.ipynb'),automatic_replay=False,
        policy=policy,cancellation='Finite CLI batch; manual exact kernel URL fallback; no immediate remote STOP claim',manual_url='https://www.kaggle.com/code/'+REF))
    old.save(operation/'DISPATCH_CLOCK.json',dict(submitted_at_epoch=time.time(),total_seconds=2400))
    try:
        fields()
        with api.build_kaggle_client() as client,single_save_transport(client),old.bootstrap().quiet():
            response=client.kernels.kernels_api_client.save_kernel(sdk_request(request)).to_dict()
        old.save(operation/'ACTUAL_SAVE_RESPONSE.json',response)
        if (response['ref'].removeprefix('/code/'),response['versionNumber'])!=(REF,1) or not response['kernelId']:
            raise ValueError('Actual recovery identity requires reconciliation')
        return dict(status='SUBMITTED_NOT_EXECUTION_OR_RELEASE_PROOF',ref=REF,kernel_id=response['kernelId'],version=1)
    except BaseException as error:
        old.save(operation/'UNKNOWN.json',old.failure(error));raise


def observe(destination):
    submission=old.read(BASE/'submission/ACTUAL_SAVE_RESPONSE.json')
    if (submission['ref'].removeprefix('/code/'),submission['versionNumber'])!=(REF,1) or type(submission['kernelId']) is not int or submission['kernelId']<=0:
        raise ValueError('Original recovery returned identity required')
    intent=old.read(BASE/'submission/INTENT.json')
    if old.sha(BASE/'PLAN.json')!=intent['plan_sha256'] or old.sha(BASE/'notebook.ipynb')!=intent['notebook_sha256']:
        raise ValueError('Submitted recovery bytes changed')
    module=observer.configured(submission=submission,notebook=old.read(BASE/'notebook.ipynb'))
    clock=old.read(BASE/'submission/DISPATCH_CLOCK.json')
    if clock['total_seconds']!=2400:raise ValueError('Original recovery clock required')
    # Read-only source check within the original037 deadline. No lifetime check
    # on old access token here: expired tokens must not prevent reconciliation.
    source=module.operation(module.SOURCE_CODE,[REF],clock['submitted_at_epoch']+2400)
    old.save(BASE/'SOURCE_VERIFIED.json',dict(comparison='ALL_NOTEBOOK_FIELDS_EQUAL_AFTER_CELL_SOURCE_JOIN',
        provider_byte_identity_claimed=False,source=source))
    return module.observe(BASE/'submission/ACTUAL_SAVE_RESPONSE.json',BASE/'submission/DISPATCH_CLOCK.json',destination)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=['prepare','submit','observe'])
    parser.add_argument('--destination');args=parser.parse_args()
    if args.command=='prepare':return prepare()
    if args.command=='observe':
        if not args.destination:raise ValueError('Explicit fresh observer destination required')
        return observe(args.destination)
    if os.name!='nt':raise ValueError('Windows provider interpreter required')
    if (BASE/'submission').exists():raise FileExistsError('Existing recovery intent; reconcile only')
    fields()
    from research.kaggle_adapter_20261024.account import authenticated_api
    with old.bootstrap().quiet():api=authenticated_api()
    return submit(api)


if __name__=='__main__':
    try:print(json.dumps(main()))
    except Exception as error:
        print(json.dumps(old.failure(error)));raise SystemExit(1) from None
