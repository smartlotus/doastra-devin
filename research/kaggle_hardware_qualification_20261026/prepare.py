"""Prepare two fixed SDK requests offline; deliberately provides no submit function."""
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/kaggle_hardware_qualification_20261026'
CASES={
 'pi0_a100':dict(shape='NvidiaTeslaA100',gpu_family='A100',min_gpu_memory_bytes=42949672960,slug='lotus30/doastra-hardware-a100-20261026-001'),
 'smol_l4':dict(shape='NvidiaL4',gpu_family='L4',min_gpu_memory_bytes=0,slug='lotus30/doastra-hardware-l4-20261026-001')}
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def notebook(case):
 raw=Path(__file__).with_name('probe.py').read_text(encoding='utf-8-sig')
 body=raw+'\nmain('+repr(CASES[case])+')\n'
 compile(body,'hardware_metadata','exec')
 return dict(cells=[dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=body.splitlines(True))],metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3')),nbformat=4,nbformat_minor=5)
def fields(case):
 c=CASES[case]
 return dict(slug=c['slug'],new_title=c['slug'].split('/')[-1],text=json.dumps(notebook(case)),language='python',kernel_type='notebook',is_private=True,enable_gpu=True,enable_tpu=False,enable_internet=False,dataset_data_sources=[],kernel_data_sources=[],session_timeout_seconds=120,machine_shape=c['shape'])
def request(case):
 # Existing SDK request interface only; no authentication or network operation.
 from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest,KernelExecutionType
 p=OUT/case;binding=json.loads((p/'BINDING.json').read_bytes())
 if sha(Path(__file__))!=binding['prepare_sha256'] or sha(Path(__file__).with_name('probe.py'))!=binding['probe_sha256']:
  raise ValueError('Prepared hardware source changed')
 if sha(p/'notebook.ipynb')!=binding['notebook_sha256']:raise ValueError('Prepared notebook changed')
 value=fields(case);saved=json.loads((p/'REQUEST_FIELDS.json').read_bytes())
 if value!=saved or value['text']!=json.dumps(json.loads((p/'notebook.ipynb').read_bytes())):raise ValueError('Prepared request differs')
 req=ApiSaveKernelRequest()
 for key,item in value.items():setattr(req,key,item)
 req.kernel_execution_type=KernelExecutionType.SAVE_AND_RUN_ALL
 return req
if __name__=='__main__':
 for case in CASES:
  p=OUT/case;p.mkdir(exist_ok=False)
  (p/'notebook.ipynb').write_text(json.dumps(notebook(case)),encoding='utf-8')
  (p/'REQUEST_FIELDS.json').write_text(json.dumps(fields(case),indent=2),encoding='utf-8')
  binding=dict(case=case,expected=CASES[case],status='PREPARED_NOT_SUBMITTED',provider_seconds=120,cell_alarm_seconds=90,automatic_replay=False,provider_calls=0,scientific_budget_changed=False,probe_sha256=sha(Path(__file__).with_name('probe.py')),prepare_sha256=sha(__file__),notebook_sha256=sha(p/'notebook.ipynb'))
  (p/'BINDING.json').write_text(json.dumps(binding,indent=2),encoding='utf-8')
 print('Prepared exactly two requests; zero provider calls')
