"""Follow only the frozen identity-source registry;never use outcomes as filters."""
import hashlib
import json
from pathlib import Path
import re

HASH_FIELDS={'initial_state_sha256','physical_root_sha256','physical_reset_sha256','root_sha256','reset_sha256'}
IDENTITY_FIELDS={'root_id','reset_seed','condition','state_id','parent_root','parent_root_id','ancestor_root_id','cut_step'}
SHA=re.compile('[a-f0-9]{64}')


def require(condition,message):
    if not condition:raise ValueError(message)


def digest(body):return hashlib.sha256(body).hexdigest()


def identities(value,path='$'):
    """Keep only identity whitelists;ignore success/loss/model-selection values."""
    output=[]
    if isinstance(value,dict):
        for key,item in value.items():
            selector=path+'.'+key
            if key in HASH_FIELDS and isinstance(item,str) and SHA.fullmatch(item):
                nearby={k:value[k] for k in IDENTITY_FIELDS if k in value and isinstance(value[k],(str,int,float,bool,type(None)))}
                output.append(dict(selector=selector,field=key,sha256=item,identity=nearby,
                    evidence_level='ORIGINAL_METADATA_IDENTITY_FIELD_ENCODING_NOT_INFERRED'))
            if key in {'physical_roots','root_physical_sha256'} and isinstance(item,dict):
                for name,sha in item.items():
                    if isinstance(sha,str) and SHA.fullmatch(sha):
                        output.append(dict(selector=selector+'.'+name,field=key,sha256=sha,identity={'root_id':name},
                            evidence_level='ORIGINAL_METADATA_PHYSICAL_MAP_ENCODING_NOT_INFERRED'))
            # Circular forbidden/exposure hash lists cannot establish provenance.
            if key.startswith('forbidden_'):continue
            output.extend(identities(item,selector))
    elif isinstance(value,list):
        for index,item in enumerate(value):output.extend(identities(item,f'{path}[{index}]'))
    return output


def read_pinned(project,path,pin):
    target=(project/path).resolve();require(target.is_relative_to(project.resolve()) and target.is_file(),'Identity source escapes project')
    require(type(pin['bytes'])is int and 0<pin['bytes']<=256*1024,'Bounded compact identity metadata required')
    body=target.read_bytes();require(len(body)==pin['bytes'] and digest(body)==pin['sha256'],'Frozen identity metadata source differs: '+path)
    return json.loads(body),dict(path=path,bytes=len(body),sha256=digest(body))


def run(task):
    task=Path(task).resolve();project=task.parents[1]
    parent=project/'.runtime/ops_ab_b_bottleneck/reports/ab_b/B02b/native_calibration/FORMAL_FROZEN_002.json'
    parent_body=parent.read_bytes();require(digest(parent_body)=='7fd59cc3ad380cef6f5ccd9eb8464509936dcc72993d8c42a1950c021118ee68','Current shared source pin differs')
    parent_spec=json.loads(parent_body)
    old_path='.runtime/ab_b_local_20261110/bottleneck_formal_002/CONTRACT_FROZEN.json'
    old,old_pin=read_pinned(project,old_path,parent_spec['opened_registry']['previous_formal_contract'])
    remaining=set(json.loads((task/'reports/ab_a_next/input_preparation/reset_encoding_004/VERIFICATION.json').read_bytes())['native_encoding_union']['B_unattributed_remainder276'])
    origin_rows=[];sources=[];all_hits={};unmatched=[]
    require(len(old['opened_registry'])==27,'Exact27-source frozen history registry required')
    for path,pin in old['opened_registry'].items():
        value,proof=read_pinned(project,path,pin);records=identities(value);index=len(sources)
        sources.append(dict(proof,identity_records=len(records),outcome_values_retained=False))
        for row in records:
            if row['sha256'] in remaining:
                origin_rows.append(dict(source_index=index,**row))
            all_hits.setdefault(row['sha256'],[]).append((index,row['selector']))
    matched=set(r['sha256'] for r in origin_rows)
    for value in sorted(remaining-matched):unmatched.append(dict(sha256=value,status='NOT_MAPPED_BY27_IDENTITY_SOURCES'))
    # Existing P1 and declared historical groups retain their own original
    # identity namespaces;matching strings add a metadata link,not encoder proof.
    previous_path=task/'reports/ab_a_next/input_preparation/ROOT_EXCLUSION_UNION_002.json';previous=json.loads(previous_path.read_bytes())
    namespace_links={}
    for group in previous['physical_hash_unions']:
        if group['namespace']=='B_FORBIDDEN_RESET_SHA256_DECLARED_MIXED_UNVERIFIED':continue
        for value in remaining & set(group['values']):namespace_links.setdefault(value,[]).append(group['namespace'])
    catalog=[dict(sha256=value,identity_origin_references=[dict(source_index=i,selector=s) for i,s in all_hits.get(value,[])],
        prior_declared_namespaces=namespace_links.get(value,[]),encoding_independently_proven=False) for value in sorted(remaining)]
    qualification=project/'.runtime/ab_b_local_20261110/bottleneck_qualification_003/shard_01/drive_relay/AB_B_B02A_RESULT.json'
    relative=qualification.relative_to(project).as_posix();value,pin=read_pinned(project,relative,old['qualification_compact'])
    engineering=parent_spec['opened_registry']['engineering_root'];engineering_records=[r for r in identities(value) if r['sha256']==engineering]
    acceptance_path='.runtime/ops_ab_b_bottleneck/reports/ab_b/B02b/QUALIFICATION_ACCEPTANCE_003.json'
    accepted,acceptance_pin=read_pinned(project,acceptance_path,old['qualification_archive_acceptance'])
    require(accepted['provider_readback']==accepted['uploaded']['provider_readback']=='FULL_BYTE_SHA256_PASS'
        and accepted['compact_result']==old['qualification_compact'] and engineering_records,
        'Engineering original compact identity/accepted archive link differs')
    return dict(schema='ab-a-next-historical-identity-origin-audit-v1',status='FROZEN_REGISTRY_IDENTITY_ORIGINS_AUDITED_NOT_INPUTS_PINNED',
        source_registry=dict(old_pin,source_count=27),sources=sources,target_hashes=276,hashes_mapped_to_original_identity_fields=len(matched),
        hashes_mapped_to_prior_declared_namespaces=len(namespace_links),hashes_not_yet_mapped=len(unmatched),identity_origin_rows=origin_rows,
        catalog=catalog,unmapped=unmatched,engineering_identity=dict(sha256=engineering,original_compact=pin,original_acceptance=acceptance_pin,
            identity_records=engineering_records,uploaded=accepted['uploaded'],evidence_level='ORIGINAL_COMPACT_AND_ACCEPTED_ARCHIVE_POINTER_RAW_NOT_REAUDITED'),
        original_fields_read_for_decision=sorted(HASH_FIELDS|IDENTITY_FIELDS),outcome_selection=False,outcome_fields_retained=False,
        new_roots_selected=False,new_sample_size_selected=False,inputs_pinned=False,allphysicalcomplete=False,
        model_loads=0,native_calls=0,provider_calls=0,
        limitations=['Metadata hash origin is separate from physical encoding equivalence','No raw trajectories/NPZ/model/native execution orcloud archive download',
            'Forbidden lists cannot provide their own source provenance','Unknown teacher exposures andunregistered ancestors remain explicit'])


def reconcile_retained_origins(task):
    """Add exact B01 identity receipts and the independently archived CPU rehash."""
    task=Path(task).resolve();project=task.parents[1];previous=run(task)
    target=set(r['sha256'] for r in previous['catalog'])
    mapped=set(r['sha256'] for r in previous['identity_origin_rows'])
    b01_path='.runtime/ab_b_local_20261110/cloud_native_001/ACCEPTANCE.json'
    b01,b01_pin=read_pinned(project,b01_path,dict(bytes=11585,
        sha256='30871562cd7fb229de2ae6f2d2a83d12bc1d4d5d702638706fbca2582ad34d60'))
    publication=b01['publication']
    require(publication['status']==publication['uploaded']['provider_readback']=='FULL_BYTE_SHA256_PASS'
        and publication['run_id']==b01['run_id']=='ab-b-b01-so100-20261110-001'
        and publication['automatic_replay'] is False,'Original B01 receipt differs')
    require(all(publication['archive'][k]==publication['uploaded'][k] for k in ('name','bytes','sha256')),
        'Original B01 archive identity differs')
    # This is a newly inspected, independently pinned B01 receipt. It is NOT
    # the later Graph-B01 receipt pinned as B01_acceptance in the old B02b freeze.
    b01_rows=identities(b01['matrix']['cases'],'$.matrix.cases')
    b01_new=(set(r['sha256'] for r in b01_rows)&target)-mapped
    require(len(b01_new)==7,'Exact7 additional B01 identity links required')
    folder=task/'reports/ab_a_next/retained_resets_cloud_002'
    acceptance=json.loads((folder/'ACCEPTANCE.json').read_bytes());receipt=json.loads((folder/'AB_A_DRIVE_RECEIPT.json').read_bytes())
    result_body=(folder/'RETAINED_RESETS.json').read_bytes();result=json.loads(result_body)
    compute=json.loads((folder/'COMPUTE.json').read_bytes())
    inputs=json.loads((task/'plans/20261112_ab_a_next/retained_resets_cpu_002/INPUTS.json').read_bytes())
    run_id='ab_a_next_a2_retained_resets_20261113_002'
    require(acceptance['status']=='CPU_AUDIT_DURABLE_ARCHIVE_ACCEPTED' and acceptance['run_id']==receipt['run_id']==run_id
        and receipt['status']==receipt['uploaded']['provider_readback']=='FULL_BYTE_SHA256_PASS'
        and receipt['automatic_replay'] is False and not acceptance['local_archive_download'],
        'Actual retained-reset CPU cloud archive not accepted')
    inventory={r['name']:r for r in receipt['archive']['files']}
    require(len(inventory)==107 and inventory['RETAINED_RESETS.json']==dict(name='RETAINED_RESETS.json',bytes=len(result_body),sha256=digest(result_body)),
        'Actual retained reset result differs from fully read-back archive')
    require(compute['run_id']==run_id and compute['error'] is None and compute['completed_sources']==['P1_RETAINED100_ORIGINAL_RESET_ARRAYS']
        and all(compute[k]==0 for k in ('native_calls','model_loads','policy_queries','optimizer_updates','new_Y_labels')),
        'Retained CPU execution bounds differ')
    require(result['status']=='ALL100_RETAINED_RESET_ARRAYS_AND_NATIVE_ENCODING_MATCH' and result['count']==100
        and result['source_compressed_bytes']==223134,'Actual100-state result differs')
    logical=set(r['logical_array_sha256'] for r in result['rows'])
    require(len(logical)==100 and logical==set(inputs['B01_original_forbidden_hashes'])
        and all(r['native_reset_vector_sha256']==r['logical_array_sha256'] and r['file_sha256']!=r['logical_array_sha256'] for r in result['rows']),
        'Retained native-vector and file namespaces differ from frozen proof')
    retained_new=(logical&target)-mapped-b01_new
    require(len(retained_new)==100 and mapped|b01_new|retained_new==target,'Historical origin coverage remains incomplete')
    return dict(schema='ab-a-next-historical-identity-origin-reconciliation-v2',
        status='ALL276_PREVIOUSLY_UNATTRIBUTED_HASH_ORIGINS_MAPPED_ENCODING_SCOPE_LIMITED',
        target_hashes=276,original_27_source_metadata_hashes=len(mapped),new_B01_identity_hashes=7,
        actual_cloud_retained_array_hashes=100,remaining_unmapped_hash_origins=0,
        B01_original_receipt=dict(b01_pin,uploaded=publication['uploaded'],
            role='Additional original native B01 receipt;not the later Graph-B01 receipt in old B02b'),
        B01_additional_identity_records=[r for r in b01_rows if r['sha256'] in b01_new],
        engineering_identity=previous['engineering_identity'],
        retained_array_cloud=dict(run_id=run_id,compute=receipt['compute'],uploaded=receipt['uploaded'],
            archive_member_count=107,source_compressed_bytes=223134,active_seconds=compute['active_seconds'],
            original_native_times=sorted(set(r['original_native_time'] for r in result['rows'])),
            original_wrapper_steps=sorted(set(r['original_wrapper_step'] for r in result['rows'])),
            namespace=result['verified_namespace'],old_misleading_label=result['previously_named_namespace'],
            compact_result_sha256=digest(result_body)),
        new_namespace_verified_hashes=sorted(logical),original_metadata_evidence=previous,
        physical_independence_proven=False,inputs_pinned=False,allphysicalcomplete=False,
        outcome_selection=False,new_roots_selected=False,new_sample_size_selected=False,automatic_replay=False,
        limitations=['All276origins now mapped;metadata origin does not prove identical encoding for every historical namespace',
            'Mixed original historical JSON documents were byte-hashed and parsed;only identity whitelists inform this audit;no outcome values retained or used forselection',
            '100existing NPZ numeric arrays were rehashed on Kaggle CPU;no simulator/model/new scientific work was replayed',
            'B01/engineering acceptance pointers were crosschecked;their original raw archives were not reaudited',
            'Unknown teacher exposures andunregistered ancestor coverage remain explicit'])
