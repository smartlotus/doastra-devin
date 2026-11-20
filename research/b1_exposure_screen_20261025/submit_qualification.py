"""Submit qualification001 exactly once, only after the frozen inputs are indexed."""
import hashlib
import json
from pathlib import Path
from .worker import write_new

ROOT=Path(__file__).resolve().parents[2]
SLUG='lotus30/doastra-b1-exposure-qualification-001'
DATASET='lotus30/doastra-b1-exposure-qual-20261025'
ENVIRONMENT='lotus30/doastra-original-cp313-environment-20261024-v2'
NOTEBOOK_SHA='a66cdc0d16bdbbe26be2103a62931c7e5b93b6a0d72f7848a301fa8c93b29969'
BINDING_SHA='0e7c9df44b412e65341dae2e4a084433caa1ee5a933fda93670b9196ab92fe39'


def index(api,slug):
    files={};token=None;seen=set()
    for _ in range(20):
        response=api.dataset_list_files(slug,page_token=token,page_size=200)
        if response.error_message:raise RuntimeError('Dataset index error')
        for row in response.dataset_files:
            if row.name in files:raise ValueError('Duplicate indexed name')
            files[row.name]=row.total_bytes
        token=response.next_page_token
        if not token:return files
        if token in seen:raise ValueError('Repeated dataset page')
        seen.add(token)
    raise ValueError('Unbounded dataset index refused')


def validate_index(actual,assets,binding_bytes):
    expected={name:ref['bytes'] for name,ref in assets.items()} | {'BINDING.json':binding_bytes}
    if any(actual.get(k)!=size for k,size in expected.items()):
        raise ValueError('Input index missing or wrong size; no submission')


def main():
    report=ROOT/'reports/kaggle_adapter_20261024'
    intent=report/'B1_EXPOSURE_QUAL_INTENT_001.json'
    if intent.exists():raise FileExistsError('Existing attempt: reconcile, never submit again')
    notebook=ROOT/'research/b1_exposure_screen_20261025/qualification001.ipynb'
    source=notebook.read_bytes()
    if hashlib.sha256(source).hexdigest()!=NOTEBOOK_SHA:raise ValueError('Notebook identity differs')
    binding_path=ROOT/'.runtime/b1_exposure_screen_20261025/qualification_packet001/BINDING.json'
    raw=binding_path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=BINDING_SHA:raise ValueError('Binding differs')
    binding=json.loads(raw)
    from research.kaggle_adapter_20261024.account import authenticated_api
    api=authenticated_api()
    actual=index(api,DATASET);validate_index(actual,binding['assets'],len(raw))
    environment=index(api,ENVIRONMENT)
    if not {'manifest.json','linux_requirements.lock'}<=set(environment):
        raise ValueError('Original environment not indexed')
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest,KernelExecutionType
    request=ApiSaveKernelRequest();request.slug=SLUG
    request.new_title='Doastra B1 Exposure Backend Qualification 001'
    request.text=source.decode('utf-8');request.language='python';request.kernel_type='notebook'
    request.is_private=True;request.enable_gpu=True;request.enable_tpu=False;request.enable_internet=False
    request.dataset_data_sources=[DATASET,ENVIRONMENT];request.session_timeout_seconds=2100
    request.machine_shape='NvidiaTeslaT4';request.kernel_execution_type=KernelExecutionType.SAVE_AND_RUN_ALL
    write_new(intent,{'slug':SLUG,'notebook_sha256':NOTEBOOK_SHA,'binding_sha256':BINDING_SHA,
        'indexed_inputs':actual,'policy_constructions':1,'optimizer_updates':1,'anchor_predictions':2,
        'native_calls':0,'provider_timeout_seconds':2100,'automatic_replay':False})
    try:
        with api.build_kaggle_client() as client:
            result=client.kernels.kernels_api_client.save_kernel(request).to_dict()
        write_new(report/'B1_EXPOSURE_QUAL_SUBMISSION_001.json',result)
        print(json.dumps(result))
    except BaseException as error:
        write_new(report/'B1_EXPOSURE_QUAL_SUBMISSION_ERROR_001.json',
                  {'error_type':type(error).__name__,'status':'UNKNOWN_RECONCILE_NO_RETRY','slug':SLUG})
        raise


if __name__=='__main__':main()
