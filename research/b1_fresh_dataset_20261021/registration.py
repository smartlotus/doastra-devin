"""Resolve merged-plan eval roots without changing the original source133/priority."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re


def read(path):return json.loads(Path(path).read_text(encoding='utf8'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()


def validate(value,original):
    if value.get('schema')!='doastra.b1.fresh120.merged_eval_registration.v1':raise ValueError('New evaluation registration required')
    if value['contract_id']!=digest({k:v for k,v in value.items() if k!='contract_id'}):raise ValueError('Registration identity differs')
    if value['registered_roots']!=original['registered_roots'] or value['base30_priority']!=original['base30_priority']:
        raise ValueError('Original133/priority must remain unchanged')
    if value['development_roots']!=list(range(941000,941020)) or value['confirmation_roots']!=list(range(942000,942040)):
        raise ValueError('Merged R0 development20/confirmation40 roots differ')
    if value['optimizer_seeds']!=[886101,886102,886103]:raise ValueError('Three fixed paired optimizer seeds required')
    groups=[value['registered_roots'],value['development_roots'],value['confirmation_roots']]
    groups+=list(value['known_historical_exclusions'].values())
    for a in range(len(groups)):
        for b in range(a+1,len(groups)):
            # Historical exclusion sets may share a root with another historical
            # description; the new source/dev/confirmation sets cannot overlap any.
            if a<3 and set(groups[a])&set(groups[b]):raise ValueError('Registered new splits overlap historical or each other')
    if value['native_execution_authorized'] or value['model_outcomes_used_for_selection']:
        raise ValueError('Metadata registration cannot become native authority/outcome selection')
    return value


def experiment(value,campaign_id):
    if not isinstance(campaign_id,str) or not re.fullmatch('[a-z0-9][a-z0-9_.-]{0,79}',campaign_id):
        raise ValueError('Explicit safe new training campaign ID required')
    return dict(campaign_id=campaign_id,doses=[30,120],seeds=list(value['optimizer_seeds']),
        model_order=[dict(id=f'dose{dose}_seed{seed}',dose=dose,seed=seed)
            for seed in value['optimizer_seeds'] for dose in (30,120)],
        development_roots=list(value['development_roots']),confirmation_roots=list(value['confirmation_roots']))


def for_export(plan_path,plan,original_path,original):
    ref=plan['evaluation_registration_ref'];name=ref['path']
    if not isinstance(name,str) or not name or '\\' in name or ':' in name or Path(name).is_absolute() or '..' in Path(name).parts:
        raise ValueError('Safe registration path relative to the export plan required')
    base=Path(plan_path).resolve().parent;path=(base/name).resolve();path.relative_to(base)
    if not 0<path.stat().st_size<=1024**2 or path.stat().st_size!=ref['bytes'] or sha(path)!=ref['sha256']:
        raise ValueError('Exact preregistration bytes differ')
    value=validate(read(path),original)
    if value['original_collection_registry_sha256']!=sha(original_path):raise ValueError('Collection root/priority registry identity differs')
    if plan['experiment']!=experiment(value,plan['experiment']['campaign_id']):raise ValueError('Export experiment does not consume the exact merged registration')
    return path,value


def build(root,output):
    root,output=Path(root),Path(output)
    original_path=root/'reports/branch1_b1_1_api_20261021/packet_v2/science/FRESH120_ROOT_REGISTRY.json'
    original=read(original_path)
    plan=root/'plans/project_review_merged_20261021/EXECUTION_PLAN.md'
    text=plan.read_text(encoding='utf8');section=text.split('### B1 30⊂120',1)[1].split('\n### ',1)[0]
    if '941000..941019' not in section or '942000..942039' not in section:raise ValueError('Merged root decision not found')
    dataset_path=root/'reports/branch1_round2_colab_20261021/CONTRACT.json';old=read(dataset_path)
    old_eval_path=root/'reports/branch1_colab_final10000_eval_v1/NATIVE_CONTRACT.json';old_eval=read(old_eval_path)
    scope_result=root/'reports/branch1_t1_cloud_qualification_r1_20261021/FINAL_RECONCILIATION.json'
    current=read(scope_result)
    if current['new_scientific_roots_OPENED']!=0 or current['model_updates']!=0:raise ValueError('Recheck new model/result exposure before registration')
    value=deepcopy(original)
    value.update(schema='doastra.b1.fresh120.merged_eval_registration.v1',
        status='REGISTERED_BEFORE_NEW_SIX_MODEL_OUTCOMES_NOT_NATIVE_ADMISSION',
        development_roots=list(range(941000,941020)),confirmation_roots=list(range(942000,942040)),
        original_collection_registry_sha256=sha(original_path),
        original_eval_reservations=dict(development_roots=original['development_roots'],
            confirmation_roots=original['confirmation_roots'],status='RETAINED_OLD_RESERVATION_NOT_USED_BY_THIS_NEW_EXPERIMENT'),
        authority=dict(path=plan.relative_to(root).as_posix(),source_sha256_at_registration=sha(plan),
            exact_B1_section=section,section_sha256=hashlib.sha256(section.encode()).hexdigest()),
        known_historical_exclusions=dict(
            old_train=[r['seed'] for r in old['episodes'] if r['partition']=='train'],
            historical_monitor=[r['seed'] for r in old['episodes'] if r['partition']=='validation'],
            old_test=[r['root'] for r in old['data']['reserved_test_metadata']],
            old_single_model_eval=old_eval['evaluation']['roots'],
            old_single_model_initials=[r['root'] for r in old_eval['initials']]),
        metadata_source_sha256={p.relative_to(root).as_posix():sha(p) for p in (original_path,dataset_path,old_eval_path,scope_result)},
        remaining_exposure_gate='Full current exposure/parent/split audit still required at native-evaluation freeze; these named metadata checks are not an exhaustive historical exposure proof',
        native_execution_authorized=False,model_outcomes_used_for_selection=False,
        generated_observations=0,native_calls=0,model_updates=0,
        inference=dict(chunk_size=16,action_steps=4,control_memory='strict_past_accepted_commands',
            primary='Unchanged original full CubePlace SuccessTracker',
            stable_lift5_role='Independent diagnostic, not a newly imposed full-place prerequisite'),
        analysis=dict(first='paired dose difference within each fixed optimizer seed',
            primary_CI='paired root-cluster resampling retaining all doses and seeds of each root',
            independent_roots=dict(development=20,confirmation=40),fixed_optimizer_seeds=3,
            confirmation_isolation='freeze all six final models and analysis before accessing confirmation'))
    value.pop('contract_id',None);value['contract_id']=digest(value);validate(value,original)
    with output.open('x',encoding='utf8') as stream:json.dump(value,stream,indent=2,ensure_ascii=False)
    return value


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--root',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();value=build(args.root,args.output)
    print(json.dumps(dict(status=value['status'],contract_id=value['contract_id'],native_calls=0,model_updates=0)))
