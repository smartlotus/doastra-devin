"""Exactly one new finite engineering qualifier; never resumes formal work."""
import ast
import json
from pathlib import Path
from research.pusht_formal_act_20261024.portable_unit.manifest import atomic,sha,read
from research.b1_exposure_screen_20261025.submit_qualification import index,validate_index,DATASET,ENVIRONMENT,BINDING_SHA

ROOT=Path(__file__).resolve().parents[2]
NOTEBOOK_SHA='c4086cd103d2d7daf62ca4c09b682f3d44db29219c73ae99f37bdb0c08726225'
SLUG='lotus30/doastra-b1-remaining-cross-process-qual001'


def main():
    report=ROOT/'reports/b1_remaining_kaggle_20261025'
    intent=report/'QUALIFICATION_INTENT_001.json'
    if intent.exists():raise FileExistsError('Reconcile existing attempt, never resubmit')
    nb=ROOT/'research/b1_remaining_kaggle_20261025/qualification001.ipynb'
    if sha(nb)!=NOTEBOOK_SHA:raise ValueError('Pinned notebook changed')
    source=nb.read_text(encoding='utf-8');notebook=json.loads(source)
    for cell in notebook['cells']:
        if cell['cell_type']=='code':ast.parse(''.join(cell['source']))
    binding=read(report/'QUALIFICATION_BINDING_001.json')
    if (binding['notebook_sha256']!=NOTEBOOK_SHA or binding['optimizer_calls']!=3
            or binding['policy_constructions']!=2 or binding['provider_seconds']!=2400):
        raise ValueError('Exact finite qualification binding required')
    for name,digest in binding['overlay'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Overlay changed since preparation')
    packet=ROOT/'.runtime/b1_exposure_screen_20261025/qualification_packet001/BINDING.json'
    if sha(packet)!=BINDING_SHA:raise ValueError('Original indexed input identity changed')
    from research.kaggle_adapter_20261024.account import authenticated_api
    api=authenticated_api()
    files=index(api,DATASET);validate_index(files,read(packet)['assets'],packet.stat().st_size)
    if not {'manifest.json','linux_requirements.lock'}<=set(index(api,ENVIRONMENT)):
        raise ValueError('Original environment index incomplete')
    with api.build_kaggle_client() as c:
        q=c.kernels.kernels_api_client.get_accelerator_quota_statistics().gpu_quota
    quota={name:getattr(q,name).total_seconds() for name in ('time_used','time_reserved','total_time_allowed')}
    # timedelta values avoid the SDK's malformed JSON duration representation.
    if quota['total_time_allowed']-quota['time_used']-quota['time_reserved']<2400:
        raise ValueError('Insufficient currently observed free GPU quota')
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest,KernelExecutionType
    request=ApiSaveKernelRequest();request.slug=SLUG
    request.new_title='Doastra B1 Remaining Cross Process Qual001'
    request.text=source;request.language='python';request.kernel_type='notebook'
    request.is_private=True;request.enable_gpu=True;request.enable_tpu=False;request.enable_internet=False
    request.dataset_data_sources=[DATASET,ENVIRONMENT];request.session_timeout_seconds=2400
    request.machine_shape='NvidiaTeslaT4';request.kernel_execution_type=KernelExecutionType.SAVE_AND_RUN_ALL
    atomic(intent,dict(binding,slug=SLUG,quota_seconds=quota,input_dataset=DATASET,
                       environment_dataset=ENVIRONMENT,status='SUBMISSION_INTENT_NO_REPLAY'))
    try:
        with api.build_kaggle_client() as c:
            result=c.kernels.kernels_api_client.save_kernel(request).to_dict()
        atomic(report/'QUALIFICATION_SUBMISSION_001.json',result);print(json.dumps(result))
    except BaseException as e:
        atomic(report/'QUALIFICATION_SUBMISSION_ERROR_001.json',dict(error_type=type(e).__name__,
            status='UNKNOWN_RECONCILE_NO_RETRY',slug=SLUG))
        raise


if __name__=='__main__':main()
