"""Close explicit historical contract references and retain root-family ancestry.

Identity metadata only: no trajectory/array/model loading and no outcome filter.
This extends a frozen exclusion union;it is not candidate physical admission.
"""
import hashlib
import json
from pathlib import Path
import re

from root_exclusion_collector import merge_ranges,relative_path

START='plans/20261012_recovery_learning/CONTRACT.json'
START_SHA='2703aac47fe141796c0f11b44d3fb6f4eec3f6cd2f6292f83d79543851b52138'
STATE_FIELDS={'id','root_id','reset_seed','seed','source_run','source_stage','source_key','cut_step',
    'initial_state_sha256','source_initial_state_sha256','parent_root','parent_root_id','ancestor_root_id'}
MAX_SOURCE_BYTES=1024*1024  # Pinned N28 metadata is786362bytes;no arrays.


def require(value,message):
    if not value:raise ValueError(message)


def covered(seed,ranges):return any(low<=seed<=high for low,high in ranges)


def state_identities(document):
    output=[]
    states=document.get('states',[])
    # Several earlier contracts use "states" for a numeric planned count.
    # A count supplies no root identity and must never become a reset seed.
    if type(states)is int or states is None:return output
    require(isinstance(states,list),'Explicit state identity list required')
    for index,value in enumerate(states):
        require(isinstance(value,dict),'State identity record differs')
        row={k:value[k] for k in sorted(STATE_FIELDS) if k in value and isinstance(value[k],(str,int,type(None)))}
        seed=row.get('reset_seed',row.get('seed'))
        if seed is None:continue
        require(type(seed)is int and ('source_run' in row or 'root_id' in row),'Explicit state-family seed required')
        if 'reset_seed' in row and 'seed' in row:require(row['reset_seed']==row['seed'],'Ambiguous state-family seed')
        for field in ('initial_state_sha256','source_initial_state_sha256'):
            if field in row:require(re.fullmatch('[a-f0-9]{64}',row[field]),'Invalid declared state identity hash')
        output.append(dict(selector=f'$.states[{index}]',reset_seed=seed,identity=row))
    return output


def collect(task,origin_project=None):
    task=Path(task).resolve();project=task.parents[1]
    old_path=task/'reports/ab_a_next/input_preparation/ROOT_EXCLUSION_UNION_002.json'
    old_body=old_path.read_bytes();old=json.loads(old_body)
    require(hashlib.sha256(old_body).hexdigest()=='60b97246d1d74ac884c8abe52976225d097e6171230678352ee522f04181dcb3',
        'Original source exclusion union differs')
    frontier=[(START,START_SHA,None)];seen={};sources=[];edges=[];records=[];unresolved=[];bytes_read=0
    while frontier:
        path,pin,parent=frontier.pop(0)
        if path in seen:
            if seen[path]!=pin:unresolved.append(dict(path=path,parent=parent,status='CONFLICTING_HISTORICAL_SOURCE_PINS'))
            continue
        require(len(seen)<64,'Bounded64-contract reference closure exceeded');seen[path]=pin
        absolute=(project/path).resolve();require(absolute.is_relative_to(project),'Historical contract escapes project')
        if not absolute.is_file():unresolved.append(dict(path=path,parent=parent,status='REFERENCED_CONTRACT_MISSING'));continue
        if absolute.stat().st_size>MAX_SOURCE_BYTES:
            unresolved.append(dict(path=path,parent=parent,status='REFERENCED_CONTRACT_OVER1MiB_METADATA_BOUND',bytes=absolute.stat().st_size));continue
        body=absolute.read_bytes();bytes_read+=len(body)
        require(0<len(body)<=MAX_SOURCE_BYTES and bytes_read<=8*1024**2,'Bounded original contract metadata exceeded')
        if hashlib.sha256(body).hexdigest()!=pin:
            unresolved.append(dict(path=path,parent=parent,status='REFERENCED_CONTRACT_BYTE_PIN_DIFFERS'));continue
        value=json.loads(body);index=len(sources)
        sources.append(dict(path=path,bytes=len(body),sha256=pin,reference_parent=parent))
        for row in state_identities(value):records.append(dict(source_index=index,**row))
        refs=value.get('inputs',{});require(isinstance(refs,dict),'Exact contract input mapping required')
        for name,digest in refs.items():
            portable=name.replace('\\','/')
            if not portable.lower().endswith('/contract.json'):continue
            try:rel=relative_path(portable,project if origin_project is None else origin_project)
            except ValueError:
                unresolved.append(dict(parent=path,status='OUTSIDE_PROJECT_CONTRACT_REFERENCE_NOT_READ'));continue
            require(isinstance(digest,str) and re.fullmatch('[a-f0-9]{64}',digest),'Invalid explicit historical contract pin')
            edges.append(dict(parent=path,child=rel,sha256=digest));frontier.append((rel,digest,path))
    seeds=sorted(set(r['reset_seed'] for r in records));prior=old['typed_seed_ranges']['RESET_SEED_EXPLICIT']
    new=[s for s in seeds if not covered(s,prior)]
    declared_hashes=sorted(set(r['identity'][key] for r in records for key in ('initial_state_sha256','source_initial_state_sha256') if key in r['identity']))
    reservation_path=task/'reports/ab_a_next/input_preparation/SHARED_POOL_RESERVATIONS_003.json'
    reservation_body=reservation_path.read_bytes();reservations=json.loads(reservation_body)
    require(hashlib.sha256(reservation_body).hexdigest()=='8947934122c3a67ed98b02a1cd0c3e6c4d4fab30fae9179ce2cdd3fe0eeb5d23',
        'Current B reservation supplement differs')
    # Preserve current B reservations independently of whether they materialized.
    reserved=[r['reset_seed'] for r in reservations['reserved_B_roots']]
    require(reserved==list(range(955113001,955113007)),'Exact6 prospective B reservations required')
    ranges=merge_ranges([tuple(r) for r in prior]+[(s,s) for s in seeds+reserved])
    unknown=old['preserved_UNKNOWN_ids']
    require(unknown==['2036103200/home/24_7101','2036103204/home/24_7101'],'Both ACT UNKNOWN exclusions required')
    require(all(covered(s,ranges) for s in range(2036103200,2036103248)),'All48 ACT families must stay excluded')
    return dict(schema='ab-a-next-explicit-contract-ancestry-exclusions-v1',
        status='BOUNDED_REFERENCE_CLOSURE_CHECKED_NOT_PHYSICAL_ADMISSION',
        original_union=dict(path=old_path.relative_to(task).as_posix(),bytes=len(old_body),sha256=hashlib.sha256(old_body).hexdigest()),
        start_contract=START,sources=sources,reference_edges=edges,identity_records=records,
        explicitly_inherited_root_seeds=seeds,newly_added_root_family_seeds=new,
        declared_initial_hashes_encoding_not_promoted=declared_hashes,reset_family_exclusion_ranges=ranges,
        current_B_reserved_seeds=reserved,current_B_reservation_pin=dict(bytes=len(reservation_body),sha256=hashlib.sha256(reservation_body).hexdigest()),
        ACT_root_family_exclusion=dict(low=2036103200,high=2036103247,
            conditions='ALL_CONDITIONS',models='ALL_MODELS',does_not_claim_full384_physical_manifest=True),
        preserved_UNKNOWN_ids=unknown,unresolved_contract_references=unresolved,
        enumerated_contract_reference_closure_complete=not unresolved,
        original_policy_training_rng_ranges=old['typed_seed_ranges']['POLICY_OR_TRAINING_RNG'],
        original_unresolved_parameter_ranges_reserved_conservatively=old['typed_seed_ranges']['UNRESOLVED_PARAMETER'],
        physical_hash_groups_original=old['physical_hash_unions'],
        inputs_pinned=False,allphysicalcomplete=False,new_roots_selected=False,outcome_selection=False,
        model_loads=0,native_calls=0,provider_calls=0,automatic_replay=False,
        limitations=['Only exact enumerated contract references are closed;not all unregistered or teacher exposure',
            'Whole initial-root family is excluded,including unavailable cuts andall descendants',
            'Logical state digests include clocks;different logical hashes do not prove different physical configuration',
            'Candidate materialization and clock-insensitive comparable physical-state bridges remain necessary'])
