"""Stage prospective source/evidence only; never claim GPU admission or data restore."""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

ROOT=Path(__file__).resolve().parents[2]


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stage(destination):
    destination=Path(destination).resolve();destination.relative_to(ROOT)
    destination.mkdir(parents=True,exist_ok=False)
    package=destination/'package';package.mkdir()
    sources={}
    def add(path,relative):
        path=Path(path).resolve();path.relative_to(ROOT)
        target=package/relative;target.parent.mkdir(parents=True,exist_ok=True)
        if relative in sources:
            if sources[relative]['sha256']!=sha(path):raise ValueError('Conflicting source mapping')
            return
        shutil.copyfile(path,target)
        sources[relative]=dict(source=path.relative_to(ROOT).as_posix(),sha256=sha(target),size_bytes=target.stat().st_size)
    snapshot=ROOT/'reports/branch1_fresh120_prepare_20261023/training_snapshot'
    for path in (snapshot/'portable_unit').glob('*.py'):add(path,'portable_unit/'+path.name)
    for path in (ROOT/'research/b1_formal30_20261024/cubeplace_unit').glob('*.py'):add(path,'cubeplace_unit/'+path.name)
    names=['research.b1_formal30_20261024.'+v for v in ('runtime','persistence','training_sequence','deployment','cold_start','cloud_entry','first_export','offline_prefix','native_contract','native_worker','native_audit','student_sequence','student_result','job_launcher')]
    names+=['research.b1_cloud_eval_20261021.adapter','research.b1_formal30_20261024.native_environment','research.b1_formal30_20261024.failure_archive']
    names+=['research.pusht_dataset192_cloud_20261022.common']
    names+=['research.pusht_formal_act_20261024.portable_unit.'+v for v in ('provider_persistence','checkpoint_store','access_boundary','manifest')]
    names+=['research.pusht_formal_eval_20261024.'+v for v in ('ledger','models','design')]
    names+=['research.pusht_act_pool_20261021.portable_unit.manifest']
    integration={}
    for name in names:
        importlib.import_module(name)
        for n in range(1,len(name.split('.'))+1):
            part='.'.join(name.split('.')[:n]);module=sys.modules[part]
            if not getattr(module,'__file__',None):continue
            relative=part.replace('.','/')+('/__init__.py' if hasattr(module,'__path__') else '.py')
            add(module.__file__,relative);integration[relative]=sha(module.__file__)
    t1=ROOT/'reports/branch1_fresh120_prepare_20261023/candidate_r3'
    t1_sources={}
    for name in ('protocol','boundary','boundary_adapter','credential_lifetime','data_lifetime','io_common','drive_transport'):
        add(t1/(name+'.py'),'b1_t1/'+name+'.py');t1_sources[name+'.py']=sha(t1/(name+'.py'))
    add(t1/'NAMESPACE.json','b1_t1/NAMESPACE.json')
    delivered=json.loads((ROOT/'reports/branch1_fresh120_prepare_20261024/FINAL_RESULT.json').read_bytes())
    for name,ref in delivered['outputs'].items():
        source=ROOT/ref['path']
        if sha(source)!=ref['sha256'] or source.stat().st_size!=ref['bytes']:raise ValueError('Original B1 delivery drift')
        add(source,'evidence/'+name)
    add(ROOT/'reports/project_review_merged_20261021/B1_FIRST_FORMAL30_STUDENT_SCOPE_20261023.json','evidence/ORIGINAL_SCIENTIFIC_SCOPE.json')
    add(ROOT/'research/b1_formal30_20261024/deployment.py','research/b1_formal30_20261024/deployment.py')
    add(ROOT/'reports/b1_formal30_20261024/TRAINING_ENVIRONMENT_INPUT.json','evidence/TRAINING_ENVIRONMENT_INPUT.json')
    add(ROOT/'reports/branch1_fresh_resume_20261022/OFFLINE_TEACHER_PREFIX_CONTRACT.json','evidence/OFFLINE_TEACHER_PREFIX_CONTRACT.json')
    template_path=ROOT/'reports/branch1_student_one_20261022/CONTRACT.json'
    template=json.loads(template_path.read_bytes())
    add(template_path,'evidence/NATIVE_TEMPLATE.json')
    add(ROOT/'reports/branch1_student_one_20261022/deployment_r2/WINDOWS_INPUTS.json','evidence/NATIVE_ENVIRONMENT_INPUT.json')
    for name,ref in template['source_files'].items():
        if name.startswith('lab/'):
            source=ROOT/'extensions/manipulation_lab'/name.removeprefix('lab/')
        elif name in ('runtime_support.py','semantics.py'):
            source=ROOT/'reports/branch1_oracle_preopen_v1'/name
        elif name=='prefix.py':
            source=ROOT/'reports/branch1_student_one_20261022'/name
        else:continue
        if sha(source)!=ref['sha256'] or source.stat().st_size!=ref['bytes']:
            raise ValueError('Original native source drift: '+name)
        add(source,'native_source/'+name)
    descriptor=dict(status='SOURCE_ONLY_NOT_ADMITTED',sources=sources,
        b1_integration_source_sha256=integration,t1_source_sha256=t1_sources,
        dataset_provider=delivered['artifact'],original_outer_contract_id=delivered['actual_input_reader']['outer_contract_id'],
        original_data_contract_id=delivered['actual_input_reader']['data_contract_id'],
        pending=['actual training environment restore','prospective manifest after exact data restore','host T1 binding','real qualification','same-VM student delivery'])
    (destination/'SOURCE_INDEX.json').write_text(json.dumps(descriptor,indent=2)+'\n')
    # A fresh isolated interpreter must import only the staged project modules.
    code="import sys,json,pathlib;sys.path.insert(0,sys.argv[1]);from cubeplace_unit import worker;from research.b1_formal30_20261024 import deployment,training_sequence,cold_start,cloud_entry,first_export,offline_prefix,native_worker,native_audit,native_contract,native_environment,student_sequence,student_result,job_launcher;from research.b1_formal30_20261024.runtime import verify_integration_sources;d=json.loads(pathlib.Path(sys.argv[2]).read_text());verify_integration_sources(sys.argv[1],{'assets':[dict(relative_path=k,sha256=v['sha256']) for k,v in d['sources'].items()],'runtime':{'b1_integration_source_sha256':d['b1_integration_source_sha256']}});print('COLD_IMPORT_AND_CLOSURE_PASS')"
    result=subprocess.run([sys.executable,'-I','-B','-c',code,str(package),str(destination/'SOURCE_INDEX.json')],cwd=package,capture_output=True,text=True)
    if result.returncode:raise RuntimeError('Cold staged import failed: '+result.stderr[-2000:])
    archive=destination/'SOURCE_PACKET.tar'
    with tarfile.open(archive,'x') as tf:
        for relative in sorted(sources):tf.add(package/relative,arcname=relative,recursive=False)
    receipt=dict(status='SOURCE_ONLY_COLD_IMPORT_AND_CLOSURE_PASS',members=len(sources),bytes=archive.stat().st_size,
                 sha256=sha(archive),dataset_reexported=False,actual_model_calls=0,cloud_calls=0,
                 source_index_sha256=sha(destination/'SOURCE_INDEX.json'))
    (destination/'PREPARED.json').write_text(json.dumps(receipt,indent=2)+'\n')
    return receipt


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--destination',required=True)
    print(json.dumps(stage(parser.parse_args().destination)))
