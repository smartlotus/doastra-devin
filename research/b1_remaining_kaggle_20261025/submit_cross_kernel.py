"""Single bounded cross-kernel engineering submission; no automatic retry."""
import ast
import json
from pathlib import Path
from research.pusht_formal_act_20261024.portable_unit.manifest import atomic, read, sha
from research.b1_exposure_screen_20261025.submit_qualification import (
    index, validate_index, DATASET, ENVIRONMENT, BINDING_SHA,
)
from .submit_qualification import SLUG as PREDECESSOR

ROOT=Path(__file__).resolve().parents[2]
REPORT=ROOT/'reports/b1_remaining_kaggle_20261025'
SLUG='lotus30/doastra-b1-cross-kernel-qual001'
NOTEBOOK_SHA='2722e69adb60629c3878696f6c71ffcb49757762d5cb2ceae2340a1c8e33eb13'


def main():
    if (REPORT/'CROSS_KERNEL_INTENT_001.json').exists():
        raise FileExistsError('Existing attempt; reconcile only')
    plan=read(REPORT/'CROSS_KERNEL_PLAN_001.json')
    notebook=Path(__file__).with_name('cross_kernel001.ipynb')
    if (sha(notebook)!=NOTEBOOK_SHA or plan['notebook_sha256']!=NOTEBOOK_SHA
            or plan['worker_sha256']!=sha(Path(__file__).with_name('cross_kernel.py'))
            or plan['acceptance_sha256']!=sha(REPORT/'QUALIFICATION_ACCEPTANCE_001.json')
            or (plan['policy_constructions'],plan['optimizer_calls'],plan['provider_seconds'])!=(1,1,2400)):
        raise ValueError('Frozen cross-kernel scope/source differs')
    nb=json.loads(notebook.read_bytes());code=''.join(nb['cells'][0]['source'])
    tree=ast.parse(code)
    # Verify every embedded original source still matches the qualified local file.
    overlay=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign)
                 and any(isinstance(t,ast.Name) and t.id=='OVERLAY' for t in n.targets))
    for name,entry in overlay.items():
        if sha(ROOT/name)!=entry['sha256']:raise ValueError('Original backend source changed')
    packet=ROOT/'.runtime/b1_exposure_screen_20261025/qualification_packet001/BINDING.json'
    if sha(packet)!=BINDING_SHA:raise ValueError('Original input binding differs')
    from research.kaggle_adapter_20261024.account import authenticated_api
    api=authenticated_api()
    validate_index(index(api,DATASET),read(packet)['assets'],packet.stat().st_size)
    if not {'manifest.json','linux_requirements.lock'}<=set(index(api,ENVIRONMENT)):
        raise ValueError('Environment input missing')
    if api.kernels_status(PREDECESSOR).to_dict()['status']!='COMPLETE':
        raise ValueError('Predecessor not terminal COMPLETE')
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest,ApiSaveKernelRequest,KernelExecutionType
    with api.build_kaggle_client() as client:
        req=ApiGetKernelRequest();req.user_name='lotus30';req.kernel_slug=PREDECESSOR.split('/')[1]
        meta=client.kernels.kernels_api_client.get_kernel(req).to_dict()['metadata']
        if (meta['id'],meta['currentVersionNumber'])!=(140710099,1):
            raise ValueError('Predecessor version changed')
        q=client.kernels.kernels_api_client.get_accelerator_quota_statistics().gpu_quota
    quota={n:getattr(q,n).total_seconds() for n in ('time_used','time_reserved','total_time_allowed')}
    if quota['total_time_allowed']-quota['time_used']-quota['time_reserved']<2400:
        raise ValueError('Insufficient free GPU quota')
    request=ApiSaveKernelRequest();request.slug=SLUG
    request.new_title='Doastra B1 Cross Kernel Qualification001'
    request.text=notebook.read_text(encoding='utf-8');request.language='python';request.kernel_type='notebook'
    request.is_private=True;request.enable_gpu=True;request.enable_tpu=False;request.enable_internet=False
    request.dataset_data_sources=[DATASET,ENVIRONMENT];request.kernel_data_sources=[PREDECESSOR]
    request.session_timeout_seconds=2400;request.machine_shape='NvidiaTeslaT4'
    request.kernel_execution_type=KernelExecutionType.SAVE_AND_RUN_ALL
    atomic(REPORT/'CROSS_KERNEL_INTENT_001.json',dict(plan,quota_seconds=quota,ref=SLUG))
    try:
        with api.build_kaggle_client() as client:
            result=client.kernels.kernels_api_client.save_kernel(request).to_dict()
        atomic(REPORT/'CROSS_KERNEL_SUBMISSION_001.json',result)
        print(json.dumps(result))
    except BaseException as error:
        atomic(REPORT/'CROSS_KERNEL_SUBMISSION_ERROR_001.json',dict(error_type=type(error).__name__,
            status='UNKNOWN_RECONCILE_NO_RESUBMISSION'))
        raise SystemExit(1) from None


if __name__=='__main__':main()
