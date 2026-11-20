"""One SDK send for an already admitted, journaled segment operation.

The parent owns scientific/quota/stop admission and canonical controller identity.
This subprocess never retries, advances a controller, or claims source acceptance.
A durable SDK attempt survives response loss and blocks a second invocation.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from research.pusht_formal_act_20261024.portable_unit.manifest import atomic, read
from .reference_outputs import normalize_ref
from .reference_dispatch import single_save_transport


def prepared_request(config, output):
    output=Path(output)
    if output.name != 'SAVE_RESPONSE_RAW.json':
        raise ValueError('Canonical raw response filename required')
    lifecycle=output.parent
    intent=read(lifecycle/'INTENT.json')
    attempt=read(lifecycle/'SAVE_ATTEMPT.json')
    state=read(lifecycle/'STATE.json')
    source=Path(config['notebook']).read_text(encoding='utf8')
    source_sha=hashlib.sha256(source.encode('utf8')).hexdigest()
    ref=normalize_ref(config['slug'])
    if (intent['schema']!='b1.provider-lifecycle.v1'
            or intent['automatic_replay'] is not False
            or intent['kernel_ref']!=ref or intent['notebook_sha256']!=source_sha
            or attempt!=dict(kernel_ref=ref,automatic_replay=False)
            or state!=intent or intent['status']!='INTENT_CREATED'
            or intent['provider_calls']!=0 or intent['budget_seconds']!=2400
            or type(config['session_timeout_seconds']) is not int
            or config['session_timeout_seconds']!=2400):
        raise ValueError('Exact existing parent attempt and frozen source required')
    if not isinstance(config['title'],str) or not config['title'].strip():
        raise ValueError('Scientific task title required')
    datasets=config['datasets']
    if not isinstance(datasets,list) or not datasets or any(not isinstance(d,str) or not d.startswith('lotus30/') for d in datasets):
        raise ValueError('Explicit private-account dataset sources required')
    if output.exists() or (lifecycle/'SDK_SEND_ATTEMPT.json').exists():
        raise FileExistsError('Existing SDK attempt/response: reconcile without resending')
    return source,source_sha,ref


def request(config,source):
    # Authentication must have run before SDK import in the CLI.
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest,KernelExecutionType
    value=ApiSaveKernelRequest()
    value.slug=config['slug'];value.new_title=config['title'];value.text=source
    value.language='python';value.kernel_type='notebook';value.is_private=True
    value.enable_gpu=True;value.enable_tpu=False;value.enable_internet=False
    value.dataset_data_sources=list(config['datasets']);value.kernel_data_sources=[]
    value.session_timeout_seconds=2400;value.machine_shape='NvidiaTeslaT4'
    value.kernel_execution_type=KernelExecutionType.SAVE_AND_RUN_ALL
    return value


def dispatch(config,output,api):
    output=Path(output)
    source,source_sha,ref=prepared_request(config,output)
    value=request(config,source)
    # Exclusive atomic publication arbitrates concurrent subprocesses and keeps
    # UNKNOWN durable even if receipt publication or the host process fails.
    atomic(output.parent/'SDK_SEND_ATTEMPT.json',dict(ref=ref,
        notebook_sha256=source_sha,automatic_replay=False,
        observed_utc=datetime.now(timezone.utc).isoformat()))
    try:
        with api.build_kaggle_client() as client, single_save_transport(client):
            raw=client.kernels.kernels_api_client.save_kernel(value).to_dict()
        atomic(output,raw)
        return raw
    except BaseException as error:
        atomic(output.parent/'SDK_SEND_ERROR.json',dict(
            status='UNKNOWN_RECONCILE_NO_RETRY',error_type=type(error).__name__))
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True);p.add_argument('--output',required=True)
    args=p.parse_args()
    try:
        config=read(args.config)
        # Reject repeats before authentication as well as inside dispatch.
        prepared_request(config,args.output)
        from research.kaggle_adapter_20261024.account import authenticated_api
        raw=dispatch(config,args.output,authenticated_api())
        print(json.dumps({'saved':True,'kernelId':raw.get('kernelId'),
                          'versionNumber':raw.get('versionNumber'),'ref':raw.get('ref')}))
    except Exception as error:
        # Never echo HTTP response bodies, credentials or signed provider URLs.
        print(json.dumps({'status':'RECONCILE_REQUIRED_NO_RETRY','error_type':type(error).__name__}))
        raise SystemExit(1)


if __name__=='__main__':main()
