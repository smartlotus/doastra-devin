"""One additional documented L4X1 metadata request, no provider operations."""
import json
from pathlib import Path
from . import prepare as original
OUT=original.OUT
CASE='smol_l4x1'
EXPECTED=dict(shape='NvidiaL4X1',gpu_family='L4',min_gpu_memory_bytes=0,slug='lotus30/doastra-hardware-l4x1-20261026-001')
sha=original.sha
def notebook():
 raw=Path(__file__).with_name('probe.py').read_text(encoding='utf-8-sig')
 body=raw+'\nmain('+repr(EXPECTED)+')\n';compile(body,'hardware_l4x1','exec')
 return dict(cells=[dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=body.splitlines(True))],metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3')),nbformat=4,nbformat_minor=5)
def fields():
 return dict(slug=EXPECTED['slug'],new_title=EXPECTED['slug'].split('/')[-1],text=json.dumps(notebook()),language='python',kernel_type='notebook',is_private=True,enable_gpu=True,enable_tpu=False,enable_internet=False,dataset_data_sources=[],kernel_data_sources=[],session_timeout_seconds=120,machine_shape=EXPECTED['shape'])
def request(case=CASE):
 if case!=CASE:raise ValueError('Only new L4X1 case')
 from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest,KernelExecutionType
 p=OUT/CASE;b=json.loads((p/'BINDING.json').read_bytes())
 if sha(__file__)!=b['prepare_sha256'] or sha(Path(__file__).with_name('probe.py'))!=b['probe_sha256']:raise ValueError('Prepared source changed')
 if sha(p/'notebook.ipynb')!=b['notebook_sha256']:raise ValueError('Notebook changed')
 value=fields()
 if value!=json.loads((p/'REQUEST_FIELDS.json').read_bytes()) or value['text']!=json.dumps(json.loads((p/'notebook.ipynb').read_bytes())):raise ValueError('Request differs')
 req=ApiSaveKernelRequest()
 for key,item in value.items():setattr(req,key,item)
 req.kernel_execution_type=KernelExecutionType.SAVE_AND_RUN_ALL
 return req
if __name__=='__main__':
 p=OUT/CASE;p.mkdir(exist_ok=False)
 (p/'notebook.ipynb').write_text(json.dumps(notebook()),encoding='utf-8')
 (p/'REQUEST_FIELDS.json').write_text(json.dumps(fields(),indent=2),encoding='utf-8')
 b=dict(case=CASE,expected=EXPECTED,status='PREPARED_NOT_SUBMITTED',provider_seconds=120,cell_alarm_seconds=90,automatic_replay=False,provider_calls=0,scientific_budget_changed=False,probe_sha256=sha(Path(__file__).with_name('probe.py')),prepare_sha256=sha(__file__),notebook_sha256=sha(p/'notebook.ipynb'),official_shape_source='https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md')
 (p/'BINDING.json').write_text(json.dumps(b,indent=2),encoding='utf-8')
 print('Prepared L4X1 only; zero provider calls')
