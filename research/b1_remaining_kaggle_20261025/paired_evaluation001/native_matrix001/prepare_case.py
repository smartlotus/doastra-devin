"""Materialize one exact matrix case after root-owned admission and input staging."""
import argparse
import shutil
from pathlib import Path
from .contract import read,sha,make_scope,validate_matrix
from .execution import immutable
from research.b1_cloud_eval_20261021.adapter import verify_package
from .deployment_binding import verify_deployment


def prepare(base,matrix_path,registration_path,template_path,single_path,key):
    base=Path(base).resolve()
    contract=read(matrix_path);registration=read(registration_path)
    validate_matrix(contract,registration)
    if sha(template_path)!=contract['native_template_sha256'] or sha(single_path)!=contract['original_single_scope_sha256']:
        raise ValueError('Original source contracts differ')
    source=base/'deployment/native_source';inference=base/'first_inference'
    case=contract['cases'][key];expected=contract['models'][case['model_id']]
    verify_package(inference,expected,source/'lab/src/manipulation_lab/env.py')
    training=read(inference/'TRAINING_CONTRACT.json')
    if training['checkpoint_sha256']!=contract['checkpoint_sha256'][case['model_id']]:
        raise ValueError('Recovery checkpoint identity differs')
    verify_deployment(base/'deployment',contract,expected)
    files={p.relative_to(source).as_posix():dict(bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(source.rglob('*')) if p.is_file() and '__pycache__' not in p.parts}
    scope=make_scope(contract,registration,key,read(template_path),read(single_path),files)
    names=['MATRIX_CONTRACT.json','EVALUATION_REGISTRATION.json','NATIVE_TEMPLATE.json','ORIGINAL_SINGLE_SCOPE.json','NATIVE_CONTRACT.json','STUDENT_BINDING.json']
    if any((base/name).exists() for name in names):raise FileExistsError('Existing case preparation must be reconciled, not overwritten')
    for src,name in zip((matrix_path,registration_path,template_path,single_path),names):
        with (base/name).open('xb') as out:out.write(Path(src).read_bytes())
    immutable(base/'NATIVE_CONTRACT.json',scope)
    immutable(base/'STUDENT_BINDING.json',dict(contract_sha256=sha(base/'NATIVE_CONTRACT.json'),model=expected,status='MATRIX_BOUND_NOT_DISPATCHED',release_eligible=False))
    return scope


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('base','matrix','registration','template','single','case'):p.add_argument('--'+name,required=True)
    a=p.parse_args();prepare(a.base,a.matrix,a.registration,a.template,a.single,a.case)
