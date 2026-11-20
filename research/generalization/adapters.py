"""Verified data-to-training preparation; reuses existing validators without loading a policy."""
from __future__ import annotations

import hashlib
import math
import sys
from collections import Counter
from pathlib import Path

from .contracts import ROOT, audit_catalog, digest, read_json, write_new


def local(path):
    path=Path(path).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError('adapter paths must stay inside doastraforgpt')
    return path


def sha(path):
    result=hashlib.sha256()
    with local(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):result.update(chunk)
    return result.hexdigest()


def spatial_modules():
    # Existing quality/cache contracts are reused read-only. Importing them does not start MuJoCo.
    src=str(ROOT/'src')
    if src not in sys.path:sys.path.insert(0,src)
    from spatial import expert_data, student_data, student_train
    return expert_data,student_data,student_train


def verify_files(files):
    if not files:raise ValueError('empty evidence file list')
    for name,expected in files.items():
        if sha(ROOT/name)!=expected:raise ValueError(f'source drift: {name}')


def import_collection(directory, cohort, required_pool, purpose='historical_development', seed_window=None):
    directory=local(directory)
    if purpose not in ('historical_development','new_cohort'):
        raise ValueError('declare historical development or a new cohort')
    if not cohort or not required_pool or any(type(n) is not int or n<1 for n in required_pool.values()):
        raise ValueError('cohort and positive candidate quotas required')
    if purpose=='new_cohort' and seed_window is None:
        raise ValueError('new cohorts require their registered collection seed window')
    manifest=read_json(directory/'manifest.json');dataset=read_json(directory/'dataset.json')
    terminal=read_json(directory/'terminal.json');gate=read_json(directory/'gate.json')
    if (dataset.get('source')!='simulation_expert' or terminal.get('status')!='COMPLETE'
            or gate.get('verdict')!='PASS' or terminal.get('dataset_sha256')!=sha(directory/'dataset.json')):
        raise ValueError('collection terminal, gate or dataset identity is invalid')
    expert,_,_=spatial_modules()
    from spatial.core import digest as original_digest
    jobs=manifest['jobs'];expected={original_digest(job):job for job in jobs}
    if len(expected)!=len(jobs):raise ValueError('duplicate registered collection jobs')
    found={p.stem:p for p in (directory/'receipts').glob('*.json')}
    if set(found)!=set(expected):raise ValueError('receipt membership differs from all registered attempts')
    files={str((directory/name).relative_to(ROOT)):sha(directory/name)
           for name in ('manifest.json','dataset.json','terminal.json','gate.json')}
    attempts=[];raw={}
    for key,job in sorted(expected.items()):
        path=found[key];row=read_json(path)
        if (row.get('id')!=key or row.get('source')!='simulation_expert'
                or row.get('metadata',{}).get('job')!=job or row.get('condition')!=job['condition']
                or row.get('cell')!=job['condition']['id'] or row.get('seed')!=job['seed']
                or row.get('split')!=job['split'] or row.get('expert_config')!=manifest['config']):
            raise ValueError(f'attempt receipt identity differs: {key}')
        source=local(row['path'])
        if not source.is_relative_to(directory/'episodes'):
            raise ValueError('attempt source is outside its collection episode directory')
        if purpose=='new_cohort' and not seed_window[0]<=row['seed']<=seed_window[1]:
            raise ValueError('historical or unregistered seed cannot be relabelled as a new cohort')
        quality=expert.verify_episode(row)
        raw[key]=row
        attempts.append({'id':key,'seed':row['seed'],'cell':row['cell'],'split':row['split'],
                         'accepted':quality['accepted'],'reasons':quality['reasons'],
                         'frames':row['frames'],'path':str(source.relative_to(ROOT)),
                         'sha256':row['sha256'],'receipt':str(path.relative_to(ROOT))})
        files[str(path.relative_to(ROOT))]=sha(path)
        files[str(source.relative_to(ROOT))]=row['sha256']
    accepted=[row for row in attempts if row['accepted']]
    dataset_rows={row['id']:row for row in dataset['episodes']}
    if len(dataset_rows)!=len(dataset['episodes']) or set(dataset_rows)!={row['id'] for row in accepted}:
        raise ValueError('accepted dataset membership differs from verified attempt receipts')
    if any(dataset_rows[key]!=raw[key] for key in dataset_rows):
        raise ValueError('dataset retyped a source receipt')
    if (gate.get('attempted')!=len(attempts) or terminal.get('attempted')!=len(attempts)
            or dataset.get('all_attempts')!=len(attempts) or dataset.get('rejected')!=len(attempts)-len(accepted)
            or gate.get('accepted')!=len(accepted) or terminal.get('accepted')!=len(accepted)):
        raise ValueError('attempt/acceptance totals disagree')
    selected=[];validation=[]
    for cell,quota in sorted(required_pool.items()):
        train=sorted((r for r in accepted if r['split']=='train' and r['cell']==cell),key=lambda r:(r['seed'],r['id']))
        valid=sorted((r for r in accepted if r['split']=='validation' and r['cell']==cell),key=lambda r:(r['seed'],r['id']))
        if len(train)<quota or not valid:raise ValueError(f'incomplete qualified pool or validation cell: {cell}')
        selected += [r['id'] for r in train[:quota]]
        validation += [r['id'] for r in valid]
    catalog=[]
    for key in selected+validation:
        row=raw[key]
        if not row['metadata'].get('capture_rgb'):raise ValueError('visual student requires recorded RGB')
        catalog.append({'id':key,'sha256':row['sha256'],'cohort':cohort,'cell':row['cell'],
                        'seed':row['seed'],'split':row['split'],'source':'simulation_expert','accepted':True,
                        'receipt':str(found[key].relative_to(ROOT)),'frames':row['frames']})
    audit_catalog(catalog)
    return {'schema':'generalization-collection-import-v1','research_track':'L1','purpose':purpose,
            'collection_seed_window':list(seed_window) if seed_window is not None else None,
            'collection':str(directory.relative_to(ROOT)),'cohort':cohort,
            'collection_identity':digest({'manifest':sha(directory/'manifest.json'),'dataset':sha(directory/'dataset.json')}),
            'candidate_rule':'first accepted per cell in (reset seed, episode ID) order',
            'required_pool':required_pool,'attempted':len(attempts),'accepted':len(accepted),
            'rejected':len(attempts)-len(accepted),'attempt_ledger':attempts,'catalog':catalog,
            'validation_ids':sorted(validation),'candidate_ids':sorted(selected),'files':files,
            'quality_validator_sha256':sha(ROOT/'src/spatial/expert_data.py'),
            'quality_rules_sha256':sha(ROOT/'src/spatial/expert.py'),
            'new_cohort_eligible':purpose=='new_cohort','execution_enabled':False,
            'limits':'Source bytes, shapes and existing quality predicate reverified. No new simulator replay or proof of statistical independence.'}


def assemble_catalog(imports, design):
    if len(imports)!=len(design['cohorts']):raise ValueError('one collection import per registered cohort required')
    if len({r['collection_identity'] for r in imports})!=len(imports):
        raise ValueError('one collection cannot be relabelled as multiple independent cohorts')
    catalog=[]
    for receipt in imports:
        if receipt.get('schema')!='generalization-collection-import-v1' or not receipt.get('new_cohort_eligible'):
            raise ValueError('historical imports are not new independent pilot cohorts')
        if receipt['required_pool']!=design['candidate_pool']:raise ValueError('candidate quotas differ from design')
        verify_files(receipt['files'])
        catalog+=receipt['catalog']
    audit_catalog(catalog)
    if {r['cohort'] for r in catalog}!=set(design['cohorts']):raise ValueError('cohort names differ from design')
    return catalog


def verify_normalization(bundle_path, expected_hash):
    import numpy as np
    bundle_path=local(bundle_path)
    if sha(bundle_path)!=expected_hash:raise ValueError('normalization bundle hash differs')
    bundle=read_json(bundle_path)
    train=bundle['train_ids'];validation=bundle['validation_ids'];catalog=bundle['catalog']
    if not train or len(train)!=len(set(train)) or set(train)&set(validation):
        raise ValueError('normalization train/validation membership is invalid')
    if any(catalog[key]['split']!='train' for key in train):
        raise ValueError('held-out data entered normalization')
    files={str(bundle_path.relative_to(ROOT)):expected_hash}
    values={'observation.state':[],'action':[]}
    for key in train:
        row=catalog[key];cache=local(row['cache']);metadata=read_json(cache/'cache.json')
        if sha(cache/'cache.json')!=row['cache_hash'] or metadata['source']!=row['source_sha256']:
            raise ValueError('normalization cache identity differs')
        files[str((cache/'cache.json').relative_to(ROOT))]=row['cache_hash']
        for feature,name,width in (('observation.state','joint_state.npy',5),('action','action_xy.npy',2)):
            path=cache/name
            if sha(path)!=metadata['files'][name]:raise ValueError('normalization cache bytes differ')
            arr=np.load(path,allow_pickle=False)
            if arr.shape!=(row['frames'],width) or not np.isfinite(arr).all():raise ValueError('normalization array shape/values')
            values[feature].append(arr.astype(np.float64));files[str(path.relative_to(ROOT))]=metadata['files'][name]
    for feature,arrays in values.items():
        x=np.concatenate(arrays)
        recomputed={'mean':x.mean(0),'std':np.maximum(x.std(0),1e-6),'min':x.min(0),'max':x.max(0)}
        for field,value in recomputed.items():
            actual=np.asarray(bundle['stats'][feature][field])
            if actual.shape!=value.shape or not np.isfinite(actual).all() or not np.allclose(actual,value,rtol=1e-7,atol=1e-8):
                raise ValueError(f'train-only normalization mismatch: {feature}/{field}')
    for camera in ('cam_top','cam_side'):
        expected={'mean':np.array([.485,.456,.406]).reshape(3,1,1),'std':np.array([.229,.224,.225]).reshape(3,1,1)}
        for field,value in expected.items():
            actual=np.asarray(bundle['stats']['observation.images.'+camera][field])
            if actual.shape!=value.shape or not np.allclose(actual,value):raise ValueError('image normalization differs from registered ImageNet constants')
    return bundle,files


def verify_cache(row):
    import numpy as np
    cache=local(row['cache']);metadata=read_json(cache/'cache.json')
    if sha(cache/'cache.json')!=row['cache_hash'] or metadata['source']!=row['source_sha256']:
        raise ValueError('student cache metadata/source mismatch')
    expected={'cam_top':(row['frames'],224,224,3),'cam_side':(row['frames'],224,224,3),
              'joint_state':(row['frames'],5),'action_xy':(row['frames'],2)}
    files={str((cache/'cache.json').relative_to(ROOT)):row['cache_hash']}
    for name,shape in expected.items():
        path=cache/(name+'.npy')
        if sha(path)!=metadata['files'].get(path.name):raise ValueError('student cache byte mismatch')
        array=np.load(path,mmap_mode='r',allow_pickle=False)
        if array.shape!=shape or not np.isfinite(array).all():raise ValueError('student cache shape/nonfinite data')
        if array.dtype!=(np.uint8 if name.startswith('cam_') else np.float32):
            raise ValueError('student cache dtype differs from the ACT data contract')
        files[str(path.relative_to(ROOT))]=metadata['files'][path.name]
    return files


def make_bundle(import_receipt, normalization_path, normalization_hash, destination):
    import numpy as np
    if import_receipt.get('schema')!='generalization-collection-import-v1':raise ValueError('verified collection import required')
    audit_catalog(import_receipt['catalog'])
    train=sorted(r['id'] for r in import_receipt['catalog'] if r['split']=='train')
    validation=sorted(r['id'] for r in import_receipt['catalog'] if r['split']=='validation')
    if train!=sorted(import_receipt['candidate_ids']) or validation!=sorted(import_receipt['validation_ids']):
        raise ValueError('candidate/validation ID lists disagree with source split membership')
    verify_files(import_receipt['files'])
    if (import_receipt['quality_validator_sha256']!=sha(ROOT/'src/spatial/expert_data.py')
            or import_receipt['quality_rules_sha256']!=sha(ROOT/'src/spatial/expert.py')):
        raise ValueError('quality validator changed; re-import the collection')
    calibration,files=verify_normalization(normalization_path,normalization_hash)
    destination=local(destination);destination.mkdir(parents=True,exist_ok=False)
    catalog={};expert,_,_=spatial_modules()
    for item in import_receipt['catalog']:
        row=read_json(ROOT/item['receipt']);existing=calibration['catalog'].get(item['id'])
        if (row['sha256']!=item['sha256'] or row['seed']!=item['seed'] or row['split']!=item['split']
                or row['cell']!=item['cell'] or row['frames']!=item['frames']):
            raise ValueError('normalized catalog differs from original source receipt')
        if sha(row['path'])!=row['sha256']:
            raise ValueError('source trajectory bytes differ from imported identity')
        if existing and existing['source_sha256']==item['sha256']:
            if any(existing[key]!=item[key] for key in ('id','cell','split','seed','frames')):
                raise ValueError('reused cache metadata differs from source membership')
            student=dict(existing)
            files.update(verify_cache(student))
        else:
            if not expert.verify_episode(row)['accepted']:raise ValueError('rejected source cannot enter training')
            cache=destination/'cache'/item['sha256'];cache.mkdir(parents=True,exist_ok=False)
            hashes={}
            with np.load(local(row['path']),allow_pickle=False) as arrays:
                for name in ('cam_top','cam_side','joint_state','action_xy'):
                    arr=arrays[name][:row['frames']]
                    if name in ('joint_state','action_xy'):arr=arr.astype(np.float32)
                    path=cache/(name+'.npy');np.save(path,arr,allow_pickle=False);hashes[path.name]=sha(path)
            write_new(cache/'cache.json',{'source':item['sha256'],'frames':row['frames'],'files':hashes})
            student={'id':item['id'],'cell':item['cell'],'split':item['split'],'seed':item['seed'],
                     'frames':item['frames'],'cache':str(cache),'cache_hash':sha(cache/'cache.json'),
                     'source_sha256':item['sha256']}
            files.update(verify_cache(student))
        catalog[item['id']]=student
    bundle={'schema':'student-data-v1','dataset':str(ROOT/import_receipt['collection']/'dataset.json'),
            'dataset_hash':sha(ROOT/import_receipt['collection']/'dataset.json'),
            'train_ids':import_receipt['candidate_ids'],'validation_ids':import_receipt['validation_ids'],
            'catalog':catalog,'stats':calibration['stats'],
            'calibration':'shared frozen train-only calibration; source separately verified',
            'research_track':'L1','cohort':import_receipt['cohort'],
            'collection_identity':import_receipt['collection_identity'],'purpose':import_receipt['purpose']}
    write_new(destination/'bundle.json',bundle)
    result={'schema':'generalization-training-bundle-v1','research_track':'L1',
            'bundle':str((destination/'bundle.json').relative_to(ROOT)),'bundle_sha256':sha(destination/'bundle.json'),
            'import_digest':digest(import_receipt),'source_files':import_receipt['files'],
            'cache_and_normalization_files':files,'training_members':len(bundle['train_ids']),
            'validation_members':len(bundle['validation_ids']),'execution_enabled':False,
            'purpose':import_receipt['purpose'],'collection_identity':import_receipt['collection_identity']}
    write_new(destination/'BUNDLE_RECEIPT.json',result)
    return result


def training_request(bundle_receipt, member_ids, optimizer_seed, updates, hours, run_path):
    _,_,train=spatial_modules()
    if bundle_receipt.get('schema')!='generalization-training-bundle-v1':raise ValueError('verified training bundle required')
    verify_files(bundle_receipt['source_files']);verify_files(bundle_receipt['cache_and_normalization_files'])
    bundle_path=local(ROOT/bundle_receipt['bundle'])
    if sha(bundle_path)!=bundle_receipt['bundle_sha256']:raise ValueError('training bundle drift')
    bundle=read_json(bundle_path)
    if not member_ids or len(member_ids)!=len(set(member_ids)) or not set(member_ids)<=set(bundle['train_ids']):
        raise ValueError('training members must be unique registered train IDs')
    if not bundle['validation_ids'] or set(bundle['validation_ids'])&set(member_ids):
        raise ValueError('validation membership missing or leaked')
    recipe=train.train_spec();recipe.update(seed=optimizer_seed,updates=updates,hours=hours)
    train.validate_train_spec(recipe)
    run=local(run_path)
    if not run.is_relative_to(ROOT/'runs') or not run.name.startswith('l1_'):
        raise ValueError('prepared training output must be a new runs/l1_* path')
    if run.exists():raise ValueError('prepared new training destination already exists')
    request={'schema':'generalization-training-request-v1','research_track':'L1','status':'PREPARED_NOT_EXECUTED',
             'execution_enabled':False,'purpose':bundle['purpose'],'entrypoint':'spatial.student_train.train',
             'arguments':{'run':str(run),'bundle':str(bundle_path),'ids':sorted(member_ids),'c':recipe,
                          'validation_cells':sorted({bundle['catalog'][key]['cell'] for key in bundle['validation_ids']})},
             'bundle_receipt_digest':digest(bundle_receipt),'bundle_hash':bundle_receipt['bundle_sha256'],
             'trainer_source_hash':sha(ROOT/'src/spatial/student_train.py'),
             'checkpoint_rule':'final_step_not_terminal_best',
             'evaluation_checkpoint':str(run/'checkpoints'/f'step_{updates:06d}'),
             'conditions_before_execution':['explicit training authorization','source/resource freeze',
                                            'shared project lock and GPU-idle verification','bounded runtime adapter acceptance']}
    request['identity']=digest(request)
    return request


def verify_training_request(request, bundle_receipt):
    body={k:v for k,v in request.items() if k!='identity'}
    if request.get('identity')!=digest(body):raise ValueError('training request identity differs')
    if request.get('bundle_receipt_digest')!=digest(bundle_receipt):raise ValueError('training bundle receipt differs')
    args=request['arguments'];recipe=args['c']
    rebuilt=training_request(bundle_receipt,args['ids'],recipe['seed'],recipe['updates'],recipe['hours'],args['run'])
    if rebuilt!=request:raise ValueError('training request no longer matches source contracts')
    return {'verdict':'PREPARATION_VERIFIED','research_track':'L1','execution_enabled':False,
            'identity':request['identity'],'checkpoint_rule':request['checkpoint_rule']}


def import_development_outcomes(run, config_path, model_id):
    """Import only a registered N9 development run, with source-bound paired outcomes."""
    script_path=str(ROOT/'scripts')
    if script_path not in sys.path:sys.path.insert(0,script_path)
    import n9_spatial_eval as n9
    import n9_spatial_report as report
    run=local(run);config_path=local(config_path);config=n9.validate(read_json(config_path))
    if not config.get('development_only') or (run/'frozen_protocol.json').exists():
        raise ValueError('formal or confirmation runs cannot be imported as development acquisition input')
    if run!=local(config['rehearsal']['root']):raise ValueError('run differs from its development configuration')
    view=n9.rehearsal_view(config);record=read_json(run/'rehearsal_record.json')
    expected_cells=[cell['id'] for cell in n9.matrix(view)]
    if (record.get('view')!='rehearsal' or record.get('excluded_from_formal_results') is not True
            or record.get('cells')!=expected_cells
            or record.get('seed_window')!=[view['evaluation']['seed_base'],
                                          view['evaluation']['seed_base']+view['evaluation']['count_per_cell']-1]):
        raise ValueError('development identity receipt disagrees with the registered scope')
    cells=[cell for cell in report.collect(run,view) if cell['model_id']==model_id]
    if not cells or len(cells)!=len(view['conditions']) or any(cell['gate']!='PASS' for cell in cells):
        raise ValueError('all registered conditions for this checkpoint must have reverified PASS evidence')
    baseline=None;rows=[];files={str(config_path.relative_to(ROOT)):sha(config_path),
                               str((run/'rehearsal_record.json').relative_to(ROOT)):sha(run/'rehearsal_record.json')}
    for cell in cells:
        identity=read_json(run/cell['cell']/'manifest.json')
        model_identity={key:identity[key] for key in ('model_id','mode','checkpoint','processors','code','batch','max_steps')}
        if baseline is None:baseline=model_identity
        if baseline!=model_identity:raise ValueError('conditions do not share a fixed checkpoint/evaluator identity')
        files.update({str((run/path).relative_to(ROOT)):value for path,value in cell['input_hashes'].items()})
        for seed,episode in sorted(cell['episodes'].items()):
            rows.append({'condition':cell['condition_id'],'reset_seed':seed,'valid':episode['valid'],
                         'success':episode['success']})
    return {'schema':'paired-development-outcomes-v1','research_track':'L1','split':'development',
            'checkpoint_id':digest(baseline),'records':rows,'synthetic':False,
            'origin':'verified_n9_development','source_run':str(run.relative_to(ROOT)),
            'source_config':str(config_path.relative_to(ROOT)),'model_id':model_id,'source_evidence':files,
            'execution_enabled':False,'limits':'Completed development records only; no new rollout, confirmation reuse or policy-noise replay.'}


def verify_development_outcomes(payload):
    if payload.get('origin')!='verified_n9_development':raise ValueError('verified development provenance required')
    actual=import_development_outcomes(ROOT/payload['source_run'],ROOT/payload['source_config'],payload['model_id'])
    if actual!=payload:raise ValueError('development payload no longer reproduces from its source records')
    return actual


def collection_request(design, cohort, hours, validation_attempts_per_cell=2):
    """Prepare bounded expert jobs; this does not call collect or claim its output exists."""
    from .contracts import validate_design
    validate_design(design)
    if cohort not in design['cohorts']:raise ValueError('unregistered collection cohort')
    if not math.isfinite(hours) or not 0<hours<=design['proposed_limits']['total_active_hours_cap']:
        raise ValueError('collection hours exceed the proposed program cap')
    if type(validation_attempts_per_cell) is not int or not 1<=validation_attempts_per_cell<=10:
        raise ValueError('bounded validation attempt count required')
    expert,_,_=spatial_modules()
    from spatial.expert import expert_config
    from spatial.core import digest as original_digest
    config=expert_config()
    train_caps={cell:max(quota,math.ceil(quota*1.25)) for cell,quota in design['candidate_pool'].items()}
    # Small spatial cells retain two spare attempts; every attempted seed remains in the ledger.
    train_caps={cell:max(cap,design['candidate_pool'][cell]+2) for cell,cap in train_caps.items()}
    span=sum(train_caps.values())+len(train_caps)*validation_attempts_per_cell
    first=design['seed_windows']['collection'][0]+design['cohorts'].index(cohort)*span
    last=first+span-1
    if last>design['seed_windows']['collection'][1]:raise ValueError('collection attempts exceed the seed reservation')
    if span*config['max_seconds']>hours*3600:
        raise ValueError('declared collection cap cannot reserve the maximum cost of every planned attempt')
    conditions={row['id']:{key:row[key] for key in ('id','kind','delta')}
                for row in design['evaluation_conditions']}
    jobs=[];seed=first
    for split,counts in (('train',train_caps),('validation',{cell:validation_attempts_per_cell for cell in train_caps})):
        for cell,count in sorted(counts.items()):
            for _ in range(count):
                jobs.append({'condition':conditions[cell],'seed':seed,'split':split,'cohort':cohort})
                seed+=1
    identity=digest({'design':digest(design),'cohort':cohort,'jobs':jobs,'config':config,'hours':hours})
    run=ROOT/'runs'/f'l1_collection_{cohort}_{identity[:12]}'
    if run.exists():raise ValueError('prepared collection destination already exists; inspect before reuse')
    return {'schema':'generalization-collection-request-v1','research_track':'L1',
            'status':'PREPARED_NOT_EXECUTED','execution_enabled':False,'identity':identity,
            'cohort':cohort,'design_digest':digest(design),'entrypoint':'spatial.expert_data.collect',
            'arguments':{'run':str(run),'jobs':jobs,'c':config,'hours':hours,'minimum_train_per_cell':1},
            'job_keys':[original_digest(job) for job in jobs],
            'required_candidate_pool':design['candidate_pool'],'train_attempt_caps':train_caps,
            'attempts':len(jobs),'seed_window':[first,last],
            'collector_source_hash':sha(ROOT/'src/spatial/expert_data.py'),
            'limits':['Collector PASS does not establish the larger candidate quotas; import must enforce them.',
                      'Individual caps do not replace the overall program time/disk/GPU preflight.',
                      'Actual execution requires explicit collection authorization and the existing project controls.']}
