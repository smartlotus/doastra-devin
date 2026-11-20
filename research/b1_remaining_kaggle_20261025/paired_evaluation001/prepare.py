"""Offline original-scope materialization; never launches or admits native work."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[3]
REG = '.runtime/b1_remaining_kaggle_20261025/original_inputs001/EVALUATION_REGISTRATION.json'
PREFIX = 'reports/b1_remaining_kaggle_20261025/COMPLETED_PREFIX_001.json'
SOURCES = [REG, PREFIX, 'plans/project_review_merged_20261021/EXECUTION_PLAN.md',
    'research/b1_cloud_eval_20261021/adapter.py', 'research/b1_cloud_eval_20261021/paired_analysis.py',
    'research/b1_formal30_20261024/cubeplace_unit/inference_export.py',
    'research/b1_formal30_20261024/native_worker.py', 'research/b1_formal30_20261024/native_contract.py',
    'research/b1_formal30_20261024/native_environment.py', 'research/b1_formal30_20261024/runtime.py',
    'research/b1_remaining_kaggle_20261025/segment_export.py',
    'research/b1_remaining_kaggle_20261025/segment_backend.py',
    'research/act_eval_suffix_kaggle_20261026/exact_runtime_integration.py',
    'research/act_time_20261021/formal_access.py']

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def matrix(reg):
    if reg['optimizer_seeds'] != [886101,886102,886103]:
        raise ValueError('Original three seeds required')
    rows=[]
    for phase,roots in [('development',list(range(941000,941020))),('confirmation',list(range(942000,942040)))]:
        if reg[phase+'_roots'] != roots:raise ValueError('Original complete roots required')
        for seed in reg['optimizer_seeds']:
            for dose in (30,120):
                for root in roots:
                    rows.append(dict(phase=phase,model_id=f'dose{dose}_seed{seed}',root=root,
                        execution_state='UNADMITTED',outcome=None,
                        prior_exposure='KNOWN_SINGLE_DEVELOPMENT_ATTEMPT_REQUIRES_ORIGINAL_ADMISSION' if
                            (phase,seed,dose,root)==('development',886101,30,941001) else 'CURRENT_RECONCILIATION_REQUIRED'))
    return rows

def inventory():
    from research.b1_remaining_kaggle_20261025.archive_retention import binding
    reg=read(ROOT/REG);prefix=read(ROOT/PREFIX)
    evidence={name:dict(sha256=sha(ROOT/name),bytes=(ROOT/name).stat().st_size) for name in SOURCES}
    archives=[]
    for name in ('first_archive','second_archive'):
        ref=prefix['evidence'][name];path=ROOT/ref['path']
        # Uncompressed TAR index only; no model/state data or full archive read.
        with tarfile.open(path,'r:') as stream:
            members=[dict(name=m.name,bytes=m.size) for m in stream.getmembers()
                     if m.isfile() and ('inference' in m.name.lower() or m.name.endswith(('RESULT.json','manifest.json','model.safetensors')))]
            small={}
            for member in stream.getmembers():
                if member.name in ('first_inference.EXPORT.json','native/episode.json','first_inference/manifest.json'):
                    if not member.isfile() or member.size>65536:raise ValueError('Unexpected small evidence member')
                    raw=stream.extractfile(member).read()
                    small[member.name]=dict(sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw),value=json.loads(raw))
        archives.append(dict(**ref,exists=True,bytes=path.stat().st_size,
            hash_scope='Historical accepted hash retained; not rehashed here',selected_member_index=members,small_member_evidence=small))
    for name in ('first_acceptance','second_acceptance'):
        ref=prefix['evidence'][name]
        if sha(ROOT/ref['path'])!=ref['sha256']:raise ValueError('Historical acceptance changed')
        evidence[ref['path']]=dict(sha256=ref['sha256'],bytes=(ROOT/ref['path']).stat().st_size)
    final=binding(10,require_archive=False)
    return dict(status='ORIGINAL_MATRIX_MATERIALIZED_NATIVE_NOT_READY',registration_contract_id=reg['contract_id'],
        cases=matrix(reg),counts=dict(models=6,development=120,confirmation=240,total=360),
        training_final_assets=dict(historical=archives,kaggle_final10000=final,
            missing_final_model_ids=['dose120_seed886102','dose30_seed886103','dose120_seed886103']),
        evidence=evidence,model_calls=0,native_calls=0,provider_calls=0,
        acceptance_scope='Small original acceptance/controller/source/release bindings only; no full archive/model revalidation',
        native_ready=False,scientific_outcomes_in_this_artifact=0)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();value=inventory()
    with args.output.open('x',encoding='utf8') as out:json.dump(value,out,indent=2,allow_nan=False)

if __name__=='__main__':main()
