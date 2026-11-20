"""Submit screen001 exactly once, only after the frozen inputs are indexed."""
import hashlib
import json
from pathlib import Path
from .worker import write_new

ROOT=Path(__file__).resolve().parents[2]
SLUG='lotus30/doastra-b1-exposure-screen-001'
DATASET='lotus30/doastra-b1-exposure-qual-20261025'
ENVIRONMENT='lotus30/doastra-original-cp313-environment-20261024-v2'
NOTEBOOK_SHA='9a5752ed20c380fba6ca366e06c45f862e5058ea3fab7e1c7692e4e22763b518'
BINDING_SHA='0e7c9df44b412e65341dae2e4a084433caa1ee5a933fda93670b9196ab92fe39'


from .submit_qualification import index, validate_index


def main():
    report=ROOT/'reports/kaggle_adapter_20261024'
    intent=report/'B1_EXPOSURE_SCREEN_INTENT_001.json'
    if intent.exists():raise FileExistsError('Existing attempt: reconcile, never submit again')
    notebook=ROOT/'research/b1_exposure_screen_20261025/screen001.ipynb'
    source=notebook.read_bytes()
    if hashlib.sha256(source).hexdigest()!=NOTEBOOK_SHA:raise ValueError('Notebook identity differs')
    binding_path=ROOT/'.runtime/b1_exposure_screen_20261025/qualification_packet001/BINDING.json'
    raw=binding_path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=BINDING_SHA:raise ValueError('Binding differs')
    binding=json.loads(raw)
    acceptance=json.loads((report/'B1_EXPOSURE_QUAL_ACCEPTANCE_001.json').read_text())
    if acceptance['status']!='QUALIFICATION_EVIDENCE_PASS_NOT_SCIENTIFIC_RESULT' or acceptance['provider_identity']['kernel_id']!=140703214:
        raise ValueError('Accepted original backend qualification required')
    from .worker import SCHEDULE_SHA
    if binding['source_members'].get('SCHEDULE.json')!=SCHEDULE_SHA:
        raise ValueError('Screen schedule binding differs')
    from research.kaggle_adapter_20261024.account import authenticated_api
    api=authenticated_api()
    actual=index(api,DATASET);validate_index(actual,binding['assets'],len(raw))
    environment=index(api,ENVIRONMENT)
    if not {'manifest.json','linux_requirements.lock'}<=set(environment):
        raise ValueError('Original environment not indexed')
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest,KernelExecutionType
    request=ApiSaveKernelRequest();request.slug=SLUG
    request.new_title='Doastra B1 Exposure Screen 001'
    request.text=source.decode('utf-8');request.language='python';request.kernel_type='notebook'
    request.is_private=True;request.enable_gpu=True;request.enable_tpu=False;request.enable_internet=False
    request.dataset_data_sources=[DATASET,ENVIRONMENT];request.session_timeout_seconds=3900
    request.machine_shape='NvidiaTeslaT4';request.kernel_execution_type=KernelExecutionType.SAVE_AND_RUN_ALL
    write_new(intent,{'slug':SLUG,'notebook_sha256':NOTEBOOK_SHA,'binding_sha256':BINDING_SHA,
        'indexed_inputs':actual,'policy_constructions':2,'optimizer_updates':2000,'anchor_predictions':2724,
        'native_calls':0,'provider_timeout_seconds':3900,'automatic_replay':False})
    try:
        with api.build_kaggle_client() as client:
            result=client.kernels.kernels_api_client.save_kernel(request).to_dict()
        write_new(report/'B1_EXPOSURE_SCREEN_SUBMISSION_001.json',result)
        print(json.dumps(result))
    except BaseException as error:
        write_new(report/'B1_EXPOSURE_SCREEN_SUBMISSION_ERROR_001.json',
                  {'error_type':type(error).__name__,'status':'UNKNOWN_RECONCILE_NO_RETRY','slug':SLUG})
        raise


if __name__=='__main__':main()
