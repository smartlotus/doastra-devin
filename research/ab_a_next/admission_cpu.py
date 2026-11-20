"""Compile bounded historical exclusions in Kaggle;select no new scientific roots."""
import base64
import hashlib
import json
import lzma
from pathlib import Path
import subprocess
import sys
import tempfile
import time


def require(value,message):
    if not value:raise ValueError(message)


def sha(body):return hashlib.sha256(body).hexdigest()
def raw(value):return (json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()


def decode_scope(work,pins):
    compressed=(work/'SCOPE_CAPSULE.xz').read_bytes()
    require(sha(compressed)==pins['source_hashes']['SCOPE_CAPSULE.xz'],'Source capsule identity differs')
    decoder=lzma.LZMADecompressor();body=decoder.decompress(compressed,max_length=12*1024**2+1)
    require(len(body)<=12*1024**2 and decoder.eof and not decoder.unused_data,'Source capsule decompression bound')
    encoded=json.loads(body);expected={r['name']:r for r in pins['scope_members']}
    require(set(encoded)==set(expected) and len(expected)==25,'Exact bounded source capsule required')
    values={}
    for name,text in encoded.items():
        value=base64.b64decode(text,validate=True);pin=expected[name]
        require(len(value)==pin['bytes'] and sha(value)==pin['sha256'],'Capsule member source differs')
        values[name]=value
    scope=json.loads(values['ADMISSION_SCOPE.json'])
    require(sha(values['ADMISSION_SCOPE.json'])==pins['scope_sha256'],'Frozen admission scope differs')
    return scope,values


def worker(numpy_path,work,pins):
    sys.path.insert(0,str(numpy_path));import numpy as np
    require(Path(np.__file__).resolve().is_relative_to(numpy_path.resolve()) and np.__version__=='2.2.6','Pinned NumPy import required')
    sys.path.insert(0,str(work));import prospective_admission as admission
    from reset_configuration_cpu import projection
    import frozen_rng_cpu as frozen
    scope,files=decode_scope(work,pins)
    context=admission.CONTEXT
    require(scope['context']['environment_sha256']==context['env_sha256'] and scope['context']['scene_sha256']==context['scene_sha256']
        and scope['context']['library_sha256']==context['library_sha256'],'Admission/source context mismatch')
    references=frozen.exact_file('NATIVE_RESET_RECORDS.json',pins['native_parent']['records'],pins['native_parent']['run_id'])
    actual=json.loads(references.read_bytes())['rows'];require(len(actual)==104,'All104 accepted actual reference records required')
    witness_path=frozen.exact_file('FROZEN_RNG_SOURCES.json',pins['rng_parent']['witness'],pins['rng_parent']['run_id'])
    witness=json.loads(witness_path.read_bytes());xml=witness['scene_xml']
    require(sha(xml.encode())==context['scene_sha256'],'Exact calibrated source scene required')
    reservation=json.loads(files[scope['reservation']['path']])
    require(sha(files[scope['reservation']['path']])==scope['reservation']['sha256'],'Typed reservation differs')
    require(reservation['candidate_blocked_seed_count']==9038 and sum(b-a+1 for a,b in reservation['candidate_blocked_seed_ranges'])==9038,'Exact9038 seed reservation count required')
    source_manifest=[dict(id=name,path=name,bytes=len(value),sha256=sha(value)) for name,value in sorted(files.items())]
    source_manifest.extend([dict(id='NATIVE_REFERENCE',path=pins['native_parent']['source']+'/NATIVE_RESET_RECORDS.json',bytes=references.stat().st_size,sha256=sha(references.read_bytes())),
        dict(id='RNG_WITNESS',path=pins['rng_parent']['source']+'/FROZEN_RNG_SOURCES.json',bytes=witness_path.stat().st_size,sha256=sha(witness_path.read_bytes()))])
    trusted=[]
    def bind(record,kind,source_id,selector):
        trusted.append(dict(source_id=source_id,selector=selector,kind=kind,record_sha256=admission.canonical_sha256(record)))
        return dict(record=record,evidence=dict(source_id=source_id,selector=selector))
    actual_envelopes=[bind(row,'ACCEPTED_NATIVE_REFERENCE','NATIVE_REFERENCE','$.rows['+str(i)+']') for i,row in enumerate(actual)]
    virtual=[];pool_counts={}
    metadata_sources={r['key']:r for r in reservation['metadata_sources']}
    for pool in scope['pools']:
        if not pool['project_geometry']:continue
        context_source=pool['context_source'];document=json.loads(files[context_source['path']])
        for key,expected in [('environment_selectors',context['env_sha256']),('scene_selectors',context['scene_sha256'])]:
            require(pool[key],'Explicit context hash selector missing')
            for selector in pool[key]:
                value=document
                for token in selector:value=value[token]
                require(value==expected,'Source context selector differs')
        sources=[context_source['path'],metadata_sources[pool['metadata']]['path'],'RNG_WITNESS']
        pool_counts[pool['label']]=pool['high']-pool['low']+1
        for seed in range(pool['low'],pool['high']+1):
            value=projection(seed,xml)
            virtual.append(dict(pool_id=pool['label'],reset_seed=seed,configuration={k:v.tolist() for k,v in value.items()},context=context,
                provenance=dict(source_ids=list(dict.fromkeys(sources)),method='SOURCE_SUPPORTED_POTENTIAL_HOME_POSE_NOT_ACTUAL_EXPOSURE')))
    scope_ids=[b['id'] for b in scope['coverage']['blockers']]
    required=['retained104_native','source_supported12_potential_pools',*scope_ids]
    resolution_records=[dict(scope='retained104_native',context=context,source_ids=['NATIVE_REFERENCE','RNG_WITNESS'],method='Accepted real native104retained home configurations'),
        dict(scope='source_supported12_potential_pools',context=context,source_ids=['ADMISSION_SCOPE.json','RNG_WITNESS'],method='Source-bound12potentialpool pose projections;not executed denominators')]
    derived=dict(virtual=virtual,resolutions=resolution_records,reservation=dict(role='NUMERIC_RESET_RESERVATION',seed_ranges=reservation['candidate_blocked_seed_ranges']))
    derived_body=raw(derived);source_manifest.append(dict(id='DERIVED_INPUTS',path='ADMISSION_CATALOG.xz::derived_inputs',bytes=len(derived_body),sha256=sha(derived_body)))
    virtual_envelopes=[bind(row,'SOURCE_SUPPORTED_PROJECTION','DERIVED_INPUTS','$.virtual['+str(i)+']') for i,row in enumerate(virtual)]
    resolutions=[bind(row,'CONTEXT_COVERAGE','DERIVED_INPUTS','$.resolutions['+str(i)+']') for i,row in enumerate(resolution_records)]
    coverage=dict(scope_id=scope['coverage']['declared_scope'],required=required,resolutions=resolutions,
        unresolved=[dict(scope=b['id'],reason=b['description']) for b in scope['coverage']['blockers']],
        global_limitations=['Teacher pretraining and unregistered exposure remain UNKNOWN;not proof of global physical novelty'])
    # Bind coverage as a derived document distinct from the source-byte scope capsule.
    derived['coverage']=coverage;derived_body=raw(derived);source_manifest[-1].update(bytes=len(derived_body),sha256=sha(derived_body))
    catalog=admission.build_catalog(actual_envelopes,bind(derived['reservation'],'NUMERIC_RESET_RESERVATIONS','DERIVED_INPUTS','$.reservation'),context,
        source_manifest,trusted,bind(coverage,'DECLARED_SCOPE','DERIVED_INPUTS','$.coverage'),virtual_envelopes)
    require(catalog['actual_count']==104 and len(catalog['alias_differences'])==3,'All104actual references and3digest differences must be retained')
    # Runtime tests transform old retained inputs only. They are not scientific candidates.
    checks=[]
    for index,row in enumerate(actual):
        candidate=dict(id='VALIDATION_ONLY_ORIGINAL_'+str(row['reset_seed']),reset_seed=row['reset_seed'],native_fields=row['native_fields'],
            native_vector_sha256=row['native_vector_sha256'],context=context,provenance=dict(source_ids=['NATIVE_REFERENCE'],method='Retained validation fixture,not newscientific root'))
        checks.append(dict(label='retained_numeric_'+str(index),record=candidate,expected='REJECTED_NUMERIC_RESERVATION'))
    import copy
    for index,row in enumerate([r for r in actual if r['original_vector_sha256']!=r['native_vector_sha256']]):
        candidate=copy.deepcopy(checks[next(i for i,r in enumerate(actual) if r['reset_seed']==row['reset_seed'])]['record'])
        candidate['reset_seed']=4000000000+index;candidate['id']='SYNTHETIC_ALIAS_ONLY_'+str(index)
        candidate['native_fields']['time']=77.;candidate['native_fields']['wrapper_step']=1
        values=admission._native_fields(candidate['native_fields']);candidate['native_vector_sha256']=admission.field_hash(values,admission.FIELDS)
        checks.append(dict(label='alias_geometry_'+str(index),record=candidate,expected='REJECTED_GEOMETRY_COLLISION'))
    base=copy.deepcopy(checks[0]['record']);base['reset_seed']=4000000003;base['id']='SYNTHETIC_UNCOVERED_ONLY';base['native_fields']['qpos'][6]=100.
    base['native_vector_sha256']=admission.field_hash(admission._native_fields(base['native_fields']),admission.FIELDS)
    checks.append(dict(label='unresolved_scope_blocks_final',record=base,expected='PENDING_DECLARED_SCOPE_COVERAGE'))
    derived['checks']=checks;derived_body=raw(derived);source_manifest[-1].update(bytes=len(derived_body),sha256=sha(derived_body))
    # Rebuild once so its source manifest binds the complete derived validation preimage.
    catalog=admission.build_catalog(actual_envelopes,dict(record=derived['reservation'],evidence=dict(source_id='DERIVED_INPUTS',selector='$.reservation')),context,
        source_manifest,trusted,dict(record=coverage,evidence=dict(source_id='DERIVED_INPUTS',selector='$.coverage')),virtual_envelopes)
    catalog_body=raw(catalog);source_manifest_evaluation=[*source_manifest,dict(id='CURRENT_CATALOG',path='ADMISSION_CATALOG.xz::catalog',bytes=len(catalog_body),sha256=sha(catalog_body))]
    bind(catalog,'EXCLUSION_CATALOG','CURRENT_CATALOG','$')
    results=[]
    for i,check in enumerate(checks):
        result=admission.evaluate_candidate(catalog,bind(check['record'],'ACTUAL_NATIVE_CANDIDATE','DERIVED_INPUTS','$.checks['+str(i)+'].record'),
            source_manifest_evaluation,trusted,stage='FINAL' if i==len(checks)-1 else 'DRAFT')
        require(result['status']==check['expected'] and result['admitted'] is False,'Validation-only admission result differs')
        results.append(dict(label=check['label'],status=result['status'],admitted=False))
    full=dict(schema='ab-a-next-cloud-exclusion-preparation-v1',catalog=catalog,derived_inputs=derived,trusted_evidence=trusted,
        evaluation_sources=source_manifest_evaluation,actual_source_sha256=pins['native_parent']['records']['sha256'],source_scope_sha256=pins['scope_sha256'],automatic_replay=False)
    packed=lzma.compress(raw(full));require(len(packed)<=512*1024,'Cloud exclusion catalog compressed bound')
    (work/'ADMISSION_CATALOG.xz').write_bytes(packed);(work/'ADMISSION_CHECKS.json').write_bytes(raw(dict(validation_only=True,rows=results,new_scientific_candidates=0)))
    return dict(schema='ab-a-next-prospective-exclusion-CPU-v1',status='EXCLUSION_CATALOG_COMPILED_DECLARED_SCOPE_PENDING',
        catalog_sha256=catalog['catalog_sha256'],actual_native_references=104,potential_pool_count=len(pool_counts),potential_pool_pose_rows=len(virtual),
        unique_potential_seeds=len({r['reset_seed'] for r in virtual}),potential_pool_counts=pool_counts,imputed_poses_are_not_actual_exposures=True,
        numeric_seed_reservations=9038,original_native_digest_differences=len(catalog['alias_differences']),validation_only_checks=len(results),
        all_validation_decisions_pass=True,new_scientific_candidates=0,new_roots_selected=False,inputs_pinned=False,
        declared_scope_blockers=coverage['unresolved'],global_limitations=coverage['global_limitations'],preserved_UNKNOWN_ids=scope['preserved_UNKNOWN_ids'],
        B_reserved_seeds=scope['B_reserved_seeds'],cloud_catalog=dict(bytes=len(packed),sha256=sha(packed)),
        native_calls=0,model_loads=0,policy_queries=0,optimizer_updates=0,new_Y_labels=0,automatic_replay=False)


def run(work,pins,deadline):
    import frozen_rng_cpu as frozen
    work=Path(work);require(Path.cwd().resolve()==Path('/kaggle/working'),'Cloud working directory required')
    manifest=frozen.exact_file('manifest.json',pins['training_manifest']);assets=json.loads(manifest.read_bytes())['assets']
    row,=[r for r in assets if r['relative_path']==pins['numpy_asset']['path']]
    require(row['sha256']==pins['numpy_asset']['sha256'] and row['size_bytes']==pins['numpy_asset']['bytes'],'Frozen NumPy source pin differs')
    wheel=manifest.parent/row['relative_path'];body=wheel.read_bytes();require(len(body)==row['size_bytes'] and sha(body)==row['sha256'],'Frozen NumPy bytes differ')
    with tempfile.TemporaryDirectory(prefix='admission-numpy-') as temporary:
        site=Path(temporary)/'site';site.mkdir();frozen.unpack_numpy(body,site)
        process=subprocess.run([sys.executable,'-I','-B',str(work/'admission_cpu.py'),'--worker',str(site),str(work)],capture_output=True,
            timeout=max(1,min(100,int(deadline-time.monotonic()))))
        require(process.returncode==0,'Isolated admission compiler failed: '+process.stderr.decode(errors='replace')[-450:])
    return json.loads((work/'ADMISSION_AUDIT.json').read_bytes())


if __name__=='__main__':
    require(sys.argv[1]=='--worker','Cloud worker entry required');site,work=map(Path,sys.argv[2:])
    result=worker(site,work,json.loads((work/'INPUTS.json').read_bytes()));(work/'ADMISSION_AUDIT.json').write_bytes(raw(result))
