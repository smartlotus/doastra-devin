"""Assemble actual portable inputs; late binding occurs on the assigned Linux VM."""
import argparse, hashlib, json, os, shutil
from pathlib import Path

ROOT=Path(__file__).resolve().parents[4]
BASE='reports/b1_remaining_kaggle_20261025/paired_evaluation001/'
MATRIX_BUDGET=dict(max_new_cases=119,max_new_native_seconds=29750,
 historical_native_seconds=97.19236277499976,max_total_native_seconds=29847.192362775)
JOB_BUDGET=dict(max_job_seconds=32150,closeout_seconds=900,max_attempted_queries=80)
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,v):
 with Path(p).open('x',encoding='utf8') as f:json.dump(v,f,indent=2)
def copy(src,dst):
 src=Path(src);dst=Path(dst);dst.parent.mkdir(parents=True,exist_ok=True)
 if src.is_symlink():raise ValueError('Symlink input rejected')
 if src.suffix=='.py':shutil.copyfile(src,dst)
 else:
  try:os.link(src,dst)
  except OSError:shutil.copyfile(src,dst)
 if sha(src)!=sha(dst):raise ValueError('Copy hash mismatch')
def tree(src,dst):
 for p in sorted(Path(src).rglob('*')):
  if p.is_file() and '__pycache__' not in p.parts:copy(p,Path(dst)/p.relative_to(src))
def prepare(destination,root=ROOT):
 root=Path(root).resolve();out=Path(destination).resolve()
 if out.exists():raise FileExistsError('Immutable packet; choose a new destination')
 deployment=root/'.runtime/b1_remaining_kaggle_20261025/paired_evaluation001/deployment_build002'
 receipt=read(root/BASE/'deployment_build002/RESULT.json')
 if sha(deployment/'manifest.json')!=receipt['manifest_sha256']:raise ValueError('Original built deployment differs')
 out.mkdir(parents=True)
 tree(deployment,out/'deployment')
 record=read(root/BASE/'native_model_inputs001/MODEL_INPUTS.json')
 for model,row in record['models'].items():
  tree(root/row['package'],out/'models'/model);row['package']='models/'+model
 write(out/'MODEL_INPUTS.json',record)
 sources=dict(registration='.runtime/b1_remaining_kaggle_20261025/original_inputs001/EVALUATION_REGISTRATION.json',
  native_template='reports/branch1_student_one_20261022/CONTRACT.json',
  single_scope='reports/project_review_merged_20261021/B1_FIRST_FORMAL30_STUDENT_SCOPE_20261023.json',
  analysis_file='research/b1_cloud_eval_20261021/paired_analysis.py',
  historical_cost_file=BASE+'execution_wrapper002/exposure_review001/HISTORICAL_COST.json',
  teacher_contract='.runtime/b1_remaining_20261024/integration003/package/evidence/OFFLINE_TEACHER_PREFIX_CONTRACT.json')
 spec={}
 for key,path in sources.items():
  name='inputs/'+Path(path).name;copy(root/path,out/name);spec[key]=name
 teacher=read(out/spec['teacher_contract'])
 for row in teacher['source_files'].values():copy(root/'.runtime/b1_remaining_kaggle_20261025/original_inputs001'/row['path'],out/'teacher'/row['path'])
 history=root/'.runtime/b1_remaining_kaggle_20261025/paired_evaluation001/historical_offline16_reuse001'
 tree(history,out/'historical')
 exposure=root/BASE/'execution_wrapper002/exposure_review001'
 copy(exposure/'EVIDENCE.json',out/'inputs/EXPOSURE_EVIDENCE.json')
 decisions=read(exposure/'EXPOSURE_DECISIONS.json')
 for row in decisions.values():row['evidence_file']='inputs/EXPOSURE_EVIDENCE.json'
 write(out/'EXPOSURES.json',decisions)
 spec.update(project_root='.',deployment='deployment',model_inputs='MODEL_INPUTS.json',
  exposures='EXPOSURES.json',historical_base='historical',teacher_root='teacher',
  matrix_budget=MATRIX_BUDGET,job_budget=JOB_BUDGET,
  diagnostics={model:dict(inference_seed=1941001,max_attempted_queries=16,reserved_seconds=300)
   for model in record['models'] if model!='dose30_seed886101'})
 write(out/'SPEC_PROSPECTIVE.json',spec)
 for name in ('entry.py','prepare.py'):copy(Path(__file__).with_name(name),out/name)
 facts=dict(status='REAL_INPUT_PACKET_NOT_RUNTIME_ADMISSION',phase='development',
  registered_cells=360,new_development_cases=119,confirmation_cells_closed=240,
  setup_seconds=1800,job_seconds=32150,provider_seconds=33950,automatic_replacements=0,
  deployment_manifest_sha256=receipt['manifest_sha256'],
  late_bound=['python','endpoint','boot_id','exchange_config','actual_access','provider_lease_deadline_epoch','storage_caps'],
  authority='Root prospective independent task decision 2026-10-27 under USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016',
  provider_calls=0,model_calls=0)
 write(out/'PREPARATION.json',facts)
 files={p.relative_to(out).as_posix():dict(bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(out.rglob('*')) if p.is_file()}
 write(out/'PACKET_INDEX.json',dict(status=facts['status'],files=files))
 return dict(**facts,packet=str(out),files=len(files),total_bytes=sum(r['bytes'] for r in files.values()),index_sha256=sha(out/'PACKET_INDEX.json'))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--destination',required=True);a=p.parse_args();print(json.dumps(prepare(a.destination)))
