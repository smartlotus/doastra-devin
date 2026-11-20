"""Fresh Linux source adapter; formal export requires the actual120 pool."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path,PurePosixPath
import shutil
import sys
import time

FEATURES=('observation.state','observation.images.cam_top','observation.images.cam_side','action')
SOURCE_SCHEMAS={'doastra.b1.cloud.first_root_qualification.v1','doastra.b1.cloud.continuation_unit.v1'}


def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        while b:=f.read(1024**2):h.update(b)
    return h.hexdigest()
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False,ensure_ascii=False).encode()).hexdigest()
def save(p,v):
    with Path(p).open('x',encoding='utf8') as f:json.dump(v,f,indent=2,allow_nan=False,ensure_ascii=False);f.write('\n')
def inside(base,name):
    part=PurePosixPath(name)
    if part.is_absolute() or '..' in part.parts or '\\' in name or ':' in name:raise ValueError('Unsafe relative artifact path')
    path=(Path(base)/name).resolve();path.relative_to(Path(base).resolve())
    if path.is_symlink():raise ValueError('Symlink input rejected')
    return path


def selection(state,registry,require120=False):
    roots=registry['registered_roots'];rows=state['rows']
    if roots!=list(range(944000,944133)) or [r['root'] for r in rows]!=roots:raise ValueError('Original133 ordered denominator differs')
    if any(r['status'] not in ('COMPLETED_SUCCESS','FAIL','UNKNOWN','NOT_RUN') for r in rows):raise ValueError('Unknown source disposition')
    priority=registry['base30_priority']
    if len(priority)!=133 or set(priority)!=set(roots):raise ValueError('Original base30 priority not a complete permutation')
    successful=[r['root'] for r in rows if r['status']=='COMPLETED_SUCCESS']
    complete=len(successful)>=120
    if require120 and not complete:raise ValueError(f'Fresh120 incomplete: {len(successful)}/120; formal export refused')
    large=successful[:120] if complete else []
    base=[r for r in priority if r in set(large)][:30] if complete else []
    return dict(status='POOL120_SELECTED_NOT_EXPORTED' if complete else 'INCOMPLETE_FRESH_POOL_TRAINING_REFUSED',
        target=120,qualified=len(successful),missing=max(0,120-len(successful)),registered=133,
        selected120_roots=large,base30_roots=base,base30_priority_sha256=digest(priority),
        dispositions=deepcopy(rows),formal_ready=False)


def checked(base,reference):
    path=inside(base,reference['path'])
    if path.stat().st_size!=reference['bytes'] or sha(path)!=reference['sha256']:raise ValueError('Source byte identity differs: '+reference['path'])
    return path


def source_unit(input_root,ref,expected):
    """Read closed raw on the cloud, preserving native/audit/commit identities."""
    import numpy as np
    paths={k:checked(input_root,v) for k,v in ref['files'].items()}
    required={'raw','receipt','commit','contract','manifest','source_admission','worker_exit','environment'}
    if set(paths)!=required:raise ValueError('Incomplete or extra source authority files')
    root=ref['root'];row,commit,contract,manifest,proof,exit_record,environment=(read(paths[k]) for k in
        ('receipt','commit','contract','manifest','source_admission','worker_exit','environment'))
    if contract['schema'] not in SOURCE_SCHEMAS or contract['source_branch']!='FRESH_SAME_CLOUD120_MAX133':raise ValueError('Unregistered fresh source profile')
    if root!=contract['root'] or contract['task_spec']!=expected['task_spec'] or contract['source_identity']!=expected['source_identity']:raise ValueError('Teacher/task/source identity drift')
    if (row['seed'],row['index'],row['source'],row['success'],row['termination'],row['error'])!=(root,root,'simulation_expert',True,'success',None):raise ValueError('Only qualified successful expert units enter training')
    raw_sha,receipt_sha,contract_sha=sha(paths['raw']),sha(paths['receipt']),sha(paths['contract'])
    if row['trace_sha256']!=raw_sha or commit['trace_sha256']!=raw_sha or commit['episode_sha256']!=receipt_sha or commit['contract_sha256']!=contract_sha or commit['root']!=root:raise ValueError('Original raw/receipt/COMMITTED chain differs')
    identity_sha=hashlib.sha256((json.dumps(manifest['identity'],sort_keys=True,allow_nan=False)+'\n').encode()).hexdigest()
    if row['identity']!=manifest['identity_hash'] or identity_sha!=manifest['identity_hash'] or manifest['identity']['source_identity']!=expected['source_identity']:raise ValueError('Scientific source manifest differs')
    if exit_record['status']!='EXACT_CHILD_EXIT_OBSERVED' or exit_record['exit_code']!=0 or exit_record['interrupted'] or exit_record['contract_sha256']!=contract_sha:raise ValueError('Closed exact native exit required')
    if environment['boot_id']!=exit_record['boot_id'] or environment['backend']!='osmesa' or environment['task_spec']!=expected['task_spec']:raise ValueError('Fresh native environment/source mismatch')
    if environment['packages']!=expected['packages']:raise ValueError('Pinned source package versions differ')
    if proof['status']!='PASS_INDEPENDENT_CLOUD_SOURCE_ADMISSION' or not proof['source_writer_exited'] or proof['source_contract_sha256']!=contract_sha:raise ValueError('Actual independent source admission required')
    if len(proof['units'])!=1 or proof['units'][0]!={'root':root,'status':'PASS','success':True,'trace_sha256':raw_sha,'episode_sha256':receipt_sha}:raise ValueError('Unit absent from independent source proof')
    n=row['steps']
    if type(n)is not int or not 1<=n<=240:raise ValueError('Invalid accepted action count')
    counts=proof['confirmed']
    for key,value in dict(accepted_controls=n,teacher_queries=n,step_attempts=n,resets=1,mj_step=250+50*n,
                          RGB_render_calls=2*(n+1),neural_policy_allocations=0,optimizer_updates=0).items():
        if counts[key]!=value:raise ValueError('Accepted-source/raw/call conservation mismatch')
    with np.load(paths['raw'],allow_pickle=False) as archive:
        arrays={k:np.asarray(archive[k]) for k in FEATURES}
        goal_pose=np.asarray(archive['goal_pose'],dtype=np.float64)
        if goal_pose.shape!=(n+1,7) or not np.isfinite(goal_pose).all():raise ValueError('Actual source goal pose must be N+1 XYZ/quaternion7')
        if not np.array_equal(goal_pose,np.broadcast_to(goal_pose[0],goal_pose.shape)):raise ValueError('Goal is not fixed and reset-known')
        goal=goal_pose[0,:3].copy()
        initial_object=np.asarray(archive['object_pose'][0],dtype=np.float64)
        clock=np.asarray(archive['time'])
    for key,a in arrays.items():
        shape=(n,4) if key=='action' else (n+1,6) if key=='observation.state' else (n+1,128,128,3)
        if a.shape!=shape:raise ValueError('N/N+1 or four-action/six-q/dualRGB128 schema differs')
        if key.startswith('observation.images'):
            if a.dtype!=np.uint8:raise ValueError('Raw RGB must be uint8')
        elif not np.isfinite(a).all():raise ValueError('Nonfinite legal feature')
    if (np.abs(arrays['action'])>1).any() or goal.shape!=(3,) or not np.isfinite(goal).all():raise ValueError('Normalized action or reset-known goal invalid')
    if clock.shape!=(n+1,) or not np.allclose(clock,np.arange(n+1)/10,rtol=0,atol=1e-12):raise ValueError('Accepted10Hz time alignment differs')
    group=digest(dict(task=expected['task_spec'],root=root,source_profile='FRESH_SAME_CLOUD120_MAX133'))
    record=dict(id=group[:20],group=group,seed=root,frames=n,partition='train',status='COLLECTED',
        initial_goal=goal.tolist(),source_manifest_sha256=sha(paths['manifest']),trace_sha256=raw_sha,
        source_index=root,source_platform='LINUX_OSMESA',source_locator_audit_only=ref['provider_locator'],files={})
    provenance=dict(id=record['id'],root=root,source_platform='LINUX_OSMESA',source_contract_sha256=contract_sha,
        source_manifest_sha256=sha(paths['manifest']),episode_receipt_sha256=receipt_sha,raw_trace_sha256=raw_sha,
        source_code_sha256=expected['source_identity'],initial_object_xy_audit_only=initial_object[:2].tolist(),
        initial_goal_xy_known_at_reset=goal[:2].tolist(),accepted_actions=n,observations=n+1,
        original_refs=ref['files'],provider_locator=ref['provider_locator'])
    return record,arrays,provenance,paths


def training_modules(snapshot):
    snapshot=Path(snapshot).resolve()
    for package in ('portable_unit','cubeplace_unit'):
        current=sys.modules.get(package)
        if current is not None and Path(current.__file__).resolve()!=snapshot/package/'__init__.py':raise ValueError('Ambient training source package differs')
    sys.path.insert(0,str(snapshot))
    from cubeplace_unit import adapter
    from portable_unit.manifest import atomic,digest as backend_digest
    return adapter,atomic,backend_digest


def export(plan_path,state_path,registry_path,source_map_path,input_root,output,snapshot):
    """Only immutable, already staged cloud data; no allocator, credentials or model."""
    import numpy as np
    plan,state,registry,source_map=map(read,(plan_path,state_path,registry_path,source_map_path))
    chosen=selection(state,registry,require120=True)
    if plan['status']!='FROZEN_FRESH120_EXPORT' or sha(registry_path)!=plan['registry_sha256']:raise ValueError('Freeze exporter policy and original priority before source decoding')
    if sha(state_path)!=plan['state_sha256'] or sha(source_map_path)!=plan['source_snapshot_sha256']:raise ValueError('Frozen full-disposition/source-map identities differ')
    if np.__version__!=plan['export_numpy_version']:raise ValueError('Freeze the actual statistics runtime before export')
    if plan['validation_role']!='HISTORICAL_MONITOR_ONLY_NO_SELECTION':raise ValueError('Unregistered validation policy')
    from registration import for_export
    registration_path,evaluation_registration=for_export(plan_path,plan,registry_path,registry)
    if source_map.get('mode')!='PROVIDER_SCIENTIFIC_SOURCE':raise ValueError('Fixture or unbound source map cannot become a training packet')
    if len(source_map['train'])!=120 or {r['root'] for r in source_map['train']}!=set(chosen['selected120_roots']):raise ValueError('Exact selected120 source mapping required')
    if len(source_map['historical_validation'])!=9:raise ValueError('Historical monitor9 required; no newholdout borrowing')
    output=Path(output).resolve()
    if output.exists():raise FileExistsError('New immutable export directory required')
    adapter,atomic,backend_digest=training_modules(snapshot)
    output.mkdir(parents=True)
    source_rows={r['root']:r for r in source_map['train']};rows=[];provenance=[];root_to_id={}
    for root in chosen['selected120_roots']:
        row,arrays,origin,paths=source_unit(input_root,source_rows[root],plan)
        root_to_id[root]=row['id']
        for key,a in arrays.items():
            relative='episodes/'+row['id']+'/'+key+'.npy';target=inside(output,relative);target.parent.mkdir(parents=True,exist_ok=True);np.save(target,a,allow_pickle=False)
            row['files'][key]=dict(path=relative,sha256=sha(target))
        for key,name in (('manifest','manifest_'+row['source_manifest_sha256']+'.json'),('receipt','episode_'+row['id']+'.json')):
            target=output/'provenance'/name;target.parent.mkdir(exist_ok=True)
            if not target.exists():shutil.copyfile(paths[key],target)
        origin['cached_features']=deepcopy(row['files']);provenance.append(origin);rows.append(row)
    base_ids=[root_to_id[r] for r in chosen['base30_roots']]
    # Validation is a separate historical source, copied from its already
    # admitted original portable view. It never contributes stats or train ids.
    for source in source_map['historical_validation']:
        row=deepcopy(source['row'])
        if row['partition']!='validation' or row['source_platform']!='WINDOWS_HISTORICAL_MONITOR':raise ValueError('Historical monitor source role differs')
        if row['seed'] in registry['registered_roots']:raise ValueError('Cross-source root overlap')
        for key in FEATURES:
            original=checked(input_root,source['feature_refs'][key]);relative='validation/'+row['id']+'/'+key+'.npy';target=inside(output,relative);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(original,target);row['files'][key]=dict(path=relative,sha256=sha(target))
        for key,filename in (('manifest_ref','manifest_'+row['source_manifest_sha256']+'.json'),('receipt_ref','episode_'+row['id']+'.json')):
            target=output/'provenance'/filename
            if not target.exists():shutil.copyfile(checked(input_root,source[key]),target)
        origin=deepcopy(source['source_chain_record']);origin.update(cached_features=deepcopy(row['files']),source_platform='WINDOWS_HISTORICAL_MONITOR')
        provenance.append(origin);rows.append(row)
    stats={}
    for key in ('observation.state','action'):
        values=np.concatenate([np.asarray(np.load(inside(output,r['files'][key]['path']),mmap_mode='r',allow_pickle=False)[:r['frames']]) for r in rows if r['id'] in set(base_ids)]).astype(np.float64)
        stats[key]=dict(mean=values.mean(0).tolist(),std=np.maximum(values.std(0),1e-3).tolist())
    experiment=deepcopy(plan['experiment'])
    m=dict(schema=adapter.SCHEMA,status='FRESH120_DATA_FROZEN_BEFORE_GPU_QUALIFICATION',line_id='branch1_cubeplace',
        parent_bundle_sha256=sha(source_map_path),parent_payload_sha256=digest(source_map),source='simulation_expert',
        source_profile='FRESH_SAME_CLOUD120_MAX133',task_contract=plan['task_contract'],
        data=dict(base30_ids=base_ids,expanded_ids=[root_to_id[r] for r in chosen['selected120_roots']],pending=[],
            validation_ids=[r['id'] for r in rows if r['partition']=='validation'],fit_ids=base_ids,
            reserved_test_metadata=plan['reserved_test_metadata'],stats_sha256=backend_digest(stats)),
        stats=stats,episodes=rows,recipe=deepcopy(adapter.RECIPE),experiment=experiment,
        validation_source_and_role=plan['validation_role'],registry_sha256=sha(registry_path),
        evaluation_registration=dict(contract_id=evaluation_registration['contract_id'],
            sha256=sha(registration_path),path='EVALUATION_REGISTRATION.json'),
        base30_priority_sha256=chosen['base30_priority_sha256'],all133_dispositions=chosen['dispositions'])
    m['contract_id']=adapter.contract_hash(m);adapter.metadata(m,formal=True);check=adapter.verify(output,m,formal=True)
    atomic(output/'cubeplace_contract.json',m);shutil.copyfile(source_map_path,output/'ORIGINAL_DATASET_RECEIPT.json')
    shutil.copyfile(registration_path,output/'EVALUATION_REGISTRATION.json')
    atomic(output/'SOURCE_ADMISSION.json',dict(schema='FRESH_SOURCE_TO_PORTABLE_VIEW_V1',status='PASS_SOURCE_AND_LEGAL_VIEW',units=provenance,test_payload_access=False,truth_in_features=False))
    atomic(output/'BASE30_IDS.json',dict(root_ids=chosen['base30_roots'],episode_ids=base_ids,priority_sha256=chosen['base30_priority_sha256']))
    atomic(output/'STATS.json',stats);atomic(output/'ALL_133_DISPOSITIONS.json',chosen['dispositions'])
    atomic(output/'ADMISSION.json',dict(status='PASS_FRESH120_SOURCE_AND_PORTABLE_VIEW_NOT_GPU_QUALIFIED',train=120,base=30,
        historical_validation_monitor=9,model_updates=0,fit_ids=base_ids,stats_sha256=backend_digest(stats),
        actual_feature_files=len(check['assets']),source_profile='FRESH_SAME_CLOUD120_MAX133'))
    return dict(status='FRESH120_EXPORTED_NOT_TRAINED',dataset_contract_id=m['contract_id'],qualified=120,base=30)


if __name__=='__main__':
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True)
    inventory=sub.add_parser('inventory');inventory.add_argument('--state',required=True);inventory.add_argument('--registry',required=True)
    build=sub.add_parser('export')
    for name in ('plan','state','registry','source-map','input-root','output','snapshot'):build.add_argument('--'+name,required=True)
    a=p.parse_args()
    if a.command=='inventory':result=selection(read(a.state),read(a.registry))
    else:result=export(a.plan,a.state,a.registry,a.source_map,a.input_root,a.output,a.snapshot)
    print(json.dumps(result,indent=2))
