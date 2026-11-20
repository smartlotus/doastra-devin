"""Prepare one private CPU export notebook; no provider SDK or model imports."""
import ast
import json
from pathlib import Path
from .segment_bridge import ROOT,INPUT,CAMPAIGN,ITEM,read,sha,save,validate_final,verify_sources

OUT=Path(__file__).with_name('export_cpu001')
BASE_SHA='c4086cd103d2d7daf62ca4c09b682f3d44db29219c73ae99f37bdb0c08726225'

def build():
    from research.b1_remaining_kaggle_20261025.archive_retention import binding
    b=binding(10,require_archive=True)
    rpath=CAMPAIGN/'unit010/export/B1_PREDECESSOR_ACCEPTANCE.json';r=validate_final(read(rpath),b)
    state=rpath.with_name('state.pt')
    if sha(state)!=r['capsule_sha256'] or state.stat().st_size!=r['capsule_bytes']:raise ValueError('Final state differs')
    outer,sources=verify_sources()
    source=ROOT/'research/b1_remaining_kaggle_20261025/qualification001.ipynb'
    if sha(source)!=BASE_SHA:raise ValueError('Original qualified bootstrap changed')
    nb=read(source);code=''.join(nb['cells'][0]['source']);tree=ast.parse(code)
    values={n.targets[0].id:ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign)
        and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ('SPEC','OVERLAY','BINDING_SHA')}
    helper=ROOT/'research/act_eval_suffix_kaggle_20261026/exact_runtime_integration.py'
    bridge=Path(__file__).with_name('segment_bridge.py')
    proof=ROOT/'.runtime/act_eval_suffix_kaggle_20261026/provider_cpu001/observations/0dcc86deca6343e8a08e1dbf133b76a3/files/act_exact_runtime_probe001/CPU_RUNTIME_READBACK.json'
    if sha(proof)!='207456e1cfce43c89c292a419f9e22908151477c327cce51c2f9563568909891':raise ValueError('Original CPU proof differs')
    overlay=values['OVERLAY']
    for name,path in [('bridge.py',bridge),('exact_runtime.py',helper)]:
        overlay[name]=dict(text=path.read_bytes().decode('utf8'),sha256=sha(path))
    # Preserve original B1 packet extraction and source/overlay checks.
    start=code.index('from pathlib import Path, PurePosixPath')
    end=code.index('sys.path.insert(0,str(base))')
    prefix=code[start:end].replace("Path('/kaggle/working/b1_remaining_qual001')","Path('/kaggle/working/b1_export_cpu001/evidence')").replace("root.mkdir(exist_ok=False)","root.mkdir(parents=True,exist_ok=False)").replace('b1_remaining_source001','b1_export_source001')
    worker='BINDING_SHA='+repr(values['BINDING_SHA'])+'\nSPEC='+repr(values['SPEC'])+'\nOVERLAY='+repr(overlay)+'\nFINAL_BINDING='+repr(b)+'\nCPU_PROOF='+repr(read(proof))+'\n'+prefix
    worker+='''
import zipfile
sys.path.insert(0,str(base))
from research.b1_exposure_screen_20261025.supervisor import supervise
import exact_runtime
cpu_inputs=list(Path('/kaggle/input').rglob('act_exact_python31316_input001.zip'))
assert len(cpu_inputs)==1
assert hashlib.sha256(cpu_inputs[0].read_bytes()).hexdigest()=='87eecdf37c532b14f5a947467b05266d9bedc7cea81ea85130f1017deeae4e1f'
assets=Path('/kaggle/temp/b1_export_python_assets');assets.mkdir(exist_ok=False)
with zipfile.ZipFile(cpu_inputs[0]) as z:
 for name in z.namelist():
  rel=PurePosixPath(name);assert not rel.is_absolute() and '..' not in rel.parts and ':' not in name and chr(92) not in name
  p=assets/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(z.read(name))
(base/'CPU_RECEIPT.json').write_text(json.dumps(CPU_PROOF,indent=2))
# Original exact-runtime helper checks receipt byte identity, so preserve original bytes below.
'''
    worker+="(base/'CPU_RECEIPT.json').write_bytes("+repr(proof.read_bytes())+")\n"
    worker+='''
(base/'CONFIG.json').write_text(json.dumps(dict(source_sha256={k:v['sha256'] for k,v in OVERLAY.items()})))
exact=exact_runtime.prepare(assets,Path('/kaggle/temp/b1_export_exact'),base,base/'CPU_RECEIPT.json')
env=exact_runtime.clean_environment(exact['runtime'],base)
env.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
candidates=[p for p in Path('/kaggle/input').rglob('manifest.json') if hashlib.sha256(p.read_bytes()).hexdigest()=='008c68fb8cbf2ba08c103d5770bafb1138259768b409dcbe286d4e78fa192c0c']
assert len(candidates)==1
setup="from pathlib import Path;import json,sys;from research.kaggle_adapter_20261024.environment import prepare;p=prepare(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],json.loads(sys.argv[4]));Path(sys.argv[5]).write_text(str(p))"
runtime=Path('/kaggle/temp/b1_export_env')
subprocess.run([exact['bootstrap_python'],'-B','-c',setup,str(candidates[0].parent),str(runtime),'008c68fb8cbf2ba08c103d5770bafb1138259768b409dcbe286d4e78fa192c0c',json.dumps(SPEC),str(root/'PYTHON.txt')],env=env,cwd=base,check=True)
python=Path((root/'PYTHON.txt').read_text())
dataset=Path('/kaggle/temp/b1_export_data')
stage="from research.pusht_formal_act_20261024.portable_unit.manifest import stage;from research.b1_exposure_screen_20261025.staging import DATA_SHA;import sys;stage(sys.argv[1],DATA_SHA,sys.argv[2])"
subprocess.run([str(python),'-B','-c',stage,str(packet/'training.bin'),str(dataset)],cwd=base,env=env,check=True)
receipts=[p for p in Path('/kaggle/input').rglob('B1_PREDECESSOR_ACCEPTANCE.json') if hashlib.sha256(p.read_bytes()).hexdigest()==FINAL_BINDING['source_acceptance_sha256']]
assert len(receipts)==1,'Mount exactly one original final input'
receipt=receipts[0];state=receipt.with_name('state.pt');assert state.is_file()
(base/'FINAL_BINDING.json').write_text(json.dumps(FINAL_BINDING))
run="import bridge,json,sys;from pathlib import Path;bridge.ROOT=Path('/kaggle/temp');bridge.INPUT=Path(sys.argv[1]);bridge.DEST=Path('/kaggle/working/b1_export_cpu001/export');bridge.DEST.mkdir(exist_ok=False);bridge.child(json.loads(Path(sys.argv[2]).read_text()),Path(sys.argv[3]),Path(sys.argv[4]))"
subprocess.run([str(python),'-B','-c',run,str(dataset),str(base/'FINAL_BINDING.json'),str(receipt),str(state)],cwd=base,env=env,check=True)
'''
    ast.parse(worker)
    # Entire restore/stage/export subprocess tree is bounded, including internal pip.
    notebook_code='''from pathlib import Path
import os,sys,time,json,signal,subprocess
started=time.monotonic()
root=Path('/kaggle/working/b1_export_cpu001');root.mkdir(exist_ok=False)
worker=Path('/kaggle/temp/b1_export_worker001.py')
'''+ 'worker.write_text('+repr(worker)+')\n'+'''
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
with (root/'WORKER.log').open('xb') as log:
 child=subprocess.Popen([sys.executable,'-B',str(worker)],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 timeout=False
 try:child.wait(timeout=max(1,1170-(time.monotonic()-started)))
 except subprocess.TimeoutExpired:
  timeout=True
  if child.poll() is None:os.killpg(child.pid,signal.SIGINT)
  try:child.wait(timeout=10)
  except subprocess.TimeoutExpired:
   if child.poll() is None:os.killpg(child.pid,signal.SIGKILL)
   child.wait(timeout=10)
receipt=dict(returncode=child.returncode,timed_out=timeout,elapsed_s=time.monotonic()-started,wall_cap_s=1200,automatic_replay=False,gpu=False,native_calls=0)
(root/'SUPERVISOR.json').write_text(json.dumps(receipt,indent=2))
assert child.returncode==0 and not timeout,'CPU export failed; retain evidence; no replay'
assert (root/'export/BRIDGE_RECEIPT.json').is_file()
'''
    ast.parse(notebook_code)
    OUT.mkdir(exist_ok=False)
    save(OUT/'notebook.ipynb',dict(nbformat=4,nbformat_minor=5,metadata={},cells=[dict(cell_type='code',execution_count=None,metadata={},outputs=[],source=notebook_code.splitlines(True))]))
    (OUT/'worker.py').write_text(worker,encoding='utf8')
    save(OUT/'PREPARED.json',dict(status='CPU_EXPORT_PREPARED_NOT_SUBMITTED',private=True,gpu=False,tpu=False,internet=False,
        wall_seconds=1200,automatic_replay=False,model=ITEM,optimizer_updates=0,native_calls=0,
        expected_model_constructions=1,expected_forward_calls=1,expected_forward_anchors=2,
        notebook_sha256=sha(OUT/'notebook.ipynb'),worker_sha256=sha(OUT/'worker.py'),
        original_bootstrap_sha256=BASE_SHA,source_hashes=sources,host_full_archive_verified=b,
        final_input=dict(state_path=str(state),state_bytes=r['capsule_bytes'],state_sha256=r['capsule_sha256'],
                        receipt_path=str(rpath),receipt_sha256=sha(rpath)),
        existing_datasets=['lotus30/doastra-original-cp313-environment-20261024-v2/1','lotus30/act-exact-runtime-cpu001-input/1','lotus30/doastra-b1-exposure-qual-20261025/1'],
        final_state_dataset='ROOT_MUST_PUBLISH_PRIVATE_EXACT_INPUT_AND_BIND_ACTUAL_VERSION',
        provider_identity=None,credential_required=False,local_model_calls=0))
    print(sha(OUT/'notebook.ipynb'))

if __name__=='__main__':build()
