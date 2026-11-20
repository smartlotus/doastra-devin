"""Bounded byte-pinned metadata collection; no independence or input admission.

No directory enumeration, provider, model, checkpoint, NPZ or native operation.
Generic seed parameters remain unresolved unless their metadata role is explicit.
"""
import ast
import csv
import hashlib
import io
import json
from pathlib import Path
import re


ACCEPTANCES = tuple(f'.runtime/ab_a_cloud/ab_a_a03_mechanism_20261111_{i:03}/ci_publisher/ACCEPTANCE.json' for i in range(1,5))


def require(value, message):
    if not value:
        raise ValueError(message)


def portable(path):
    return re.sub('/+', '/', str(path).replace('\\','/')).rstrip('/')


def relative_path(path, project):
    value, base = portable(path), portable(project)
    if value.lower().startswith(base.lower()+'/'):
        value = value[len(base)+1:]
    require(not value.startswith('/') and not re.match(r'^[A-Za-z]:',value) and
            '..' not in value.split('/') and all(value.split('/')), 'Source path outside exact project whitelist')
    return value


def pinned(project, row):
    rel=relative_path(row['path'],project)
    path=Path(project)/rel
    require(path.resolve().is_relative_to(Path(project).resolve()), 'Resolved source escapes project')
    body=path.read_bytes()
    require(len(body)==int(row['bytes']) and hashlib.sha256(body).hexdigest()==row['sha256'], 'Pinned metadata byte proof differs: '+rel)
    return rel,body


def select(value, selector):
    """Simple JSONPath: $.key, [integer], [*]; never evaluate code."""
    require(isinstance(selector,str) and selector.startswith('$'), 'UNRESOLVED_SELECTOR')
    tokens=[];position=1
    while position<len(selector):
        match=re.match(r'(?:\.([A-Za-z_][A-Za-z0-9_-]*)|\[(\*|[0-9]+)\])',selector[position:])
        require(match is not None, 'UNRESOLVED_SELECTOR')
        tokens.append(('key',match[1]) if match[1] else ('index',match[2]));position+=len(match[0])
    current=[value]
    for kind,token in tokens:
        result=[]
        for item in current:
            if kind=='key':
                require(isinstance(item,dict) and token in item, 'UNRESOLVED_SELECTOR')
                result.append(item[token])
            else:
                require(isinstance(item,list), 'UNRESOLVED_SELECTOR')
                if token=='*':result.extend(item)
                else:
                    require(int(token)<len(item),'UNRESOLVED_SELECTOR');result.append(item[int(token)])
        current=result
    return current


def seed_role(field, source):
    low=field.lower();last=re.split(r'\.|\[',low)[-1]
    if any(k in low for k in ['query_seed','policy_seed','sample_seed','optimization_seed','training_seed','inference_seed']):
        return 'POLICY_OR_TRAINING_RNG'
    if '.model' in low and ('seed' in low):return 'POLICY_OR_TRAINING_RNG'
    if 'reset_seed' in low or 'evaluation_root_ids' in low:return 'RESET_SEED_EXPLICIT'
    if re.search(r'\.seed$',low) and ('.resets[' in low or source.endswith('RESETS_MATERIALIZED.json')):
        return 'RESET_SEED_EXPLICIT'
    return 'UNRESOLVED_PARAMETER'


def merge_ranges(values):
    out=[]
    for low,high in sorted(set(values)):
        require(type(low)is int and type(high)is int and low<=high, 'Invalid typed integer range')
        if out and low<=out[-1][1]+1:out[-1][1]=max(high,out[-1][1])
        else:out.append([low,high])
    return out


def merge_a03(existing, rows):
    for row in rows:
        value={k:row[k] for k in ['root_id','reset_seed','condition','physical_root_sha256','snapshot_sha256']}
        key=value['root_id']
        for field in ['physical_root_sha256','snapshot_sha256']:
            require(isinstance(value[field],str) and re.fullmatch('[a-f0-9]{64}',value[field]),'Invalid A03 materialized hash')
        require(key not in existing or existing[key]==value,'A03 cross-shard root identity conflict')
        existing[key]=value


def collect(project, audit, ledger_path):
    """Read only audit source pins plus four ledger-pinned A03 acceptances.

    Root passes the already validated audit document and exact A0 ledger path.
    Returned static unions remain NOT_INPUTS_PINNED; no new roots are selected.
    """
    require(len(audit['sources'])==52,'Expected exact52-source audit whitelist')
    pins=[];unresolved=[];seed_records=set();hashes={};root_records={};unknown=[];seen=set()
    def seeds(field,values,source):
        role=seed_role(field,source)
        if type(values)is int:values=[values]
        if isinstance(values,list) and all(type(v)is int for v in values):
            for v in values:seed_records.add((role,v,v,source,field))
    def physical(namespace,encoding,values):
        if isinstance(values,str):values=[values]
        if not isinstance(values,list):return
        key=(namespace,encoding)
        for v in values:
            require(isinstance(v,str) and re.fullmatch('[a-f0-9]{64}',v),'Invalid physical hash metadata')
            hashes.setdefault(key,set()).add(v)
    def harvest(value,field,source):
        if isinstance(value,dict):
            # Project only pre-outcome root identity fields.
            if 'reset_seed' in value and ('root_id' in value or 'id' in value):
                r={k:value[k] for k in ['root_id','id','reset_seed','condition','target_offset_xy_m','train_episode_id','parent_root'] if k in value}
                root_records[(source,field)]=r
            for k,v in value.items():
                f=field+'.'+k
                if k in {'outcome','outcomes','success','results','truth','metrics','trajectory','actions','modules','training','checkpoints'}:continue
                if 'seed' in k or k in {'evaluation_root_ids','count','max_probe','base','probe_bound'}:seeds(f,v,source)
                if k=='physical_root_sha256':physical('DECLARED_PHYSICAL_ROOT_SHA256_UNVERIFIED_ENCODING','physical_root_sha256',v)
                if k=='initial_state_sha256':physical('DECLARED_INITIAL_STATE_SHA256_UNVERIFIED_ENCODING','initial_state_sha256',v)
                harvest(v,f,source)
        elif isinstance(value,list):
            for i,v in enumerate(value):harvest(v,field+f'[{i}]',source)
    for row in audit['sources']:
        rel,body=pinned(project,row)
        require(rel not in seen,'Duplicate source whitelist path');seen.add(rel)
        pin=dict(path=rel,bytes=len(body),sha256=row['sha256'],selectors=[]);pins.append(pin)
        if not rel.endswith('.json'):
            if rel.endswith('/finite_chain/common.py'):
                tree=ast.parse(body.decode('utf8'))
                for statement in tree.body:
                    if isinstance(statement,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='UNKNOWN' for t in statement.targets):
                        unknown=ast.literal_eval(statement.value)
            continue
        document=json.loads(body)
        selectors=list(row.get('field_selectors',[]))+[x['selector'] for x in row.get('identity_fields',[])]
        # Explicit wrapper resolution fixes the audit's abbreviated freeze paths.
        for selector in dict.fromkeys(selectors):
            actual=selector
            if isinstance(document,dict) and 'spec' in document and selector.startswith('$.') and selector.split('.')[1] not in document:
                actual='$.spec.'+selector[2:]
            try:
                values=select(document,actual)
            except ValueError:
                unresolved.append(dict(source=rel,selector=selector,status='UNRESOLVED_SELECTOR'));continue
            pin['selectors'].append(dict(requested=selector,resolved=actual))
            for value in values:
                seeds(actual,value,rel);harvest(value,actual,rel)
                if actual.endswith('.forbidden_reset_sha256'):
                    physical('B_FORBIDDEN_RESET_SHA256_DECLARED_MIXED_UNVERIFIED','forbidden_reset_sha256',value)
                elif actual.endswith('.forbidden_root_sha256'):
                    physical('A03_INHERITED_P1_ORIGINAL_RESET_NPZ_SHA256','forbidden_root_sha256',value)
        # Exact registries carry hash namespaces and parameter roles themselves.
        registry=document.get('registry') if isinstance(document,dict) else None
        if isinstance(registry,dict):
            for group in registry.get('physical_hashes',[]):
                physical(group.get('namespace','UNKNOWN_NAMESPACE'),'registry.physical_hashes.sha256',group.get('sha256',[]))
            for value in registry.get('seed_ranges',[]):
                role=seed_role(value['field'],value['source'])
                seed_records.add((role,value['low'],value['high'],value['source'],value['field']))
        if rel.endswith('OUTPUT_CONTRACT.json'):
            values=document.get('experiment',{}).get('evaluation_root_ids')
            require(isinstance(values,list) and len(set(values))==48,'ACT explicit48-root metadata differs')
            seeds('$.experiment.evaluation_root_ids',values,rel)
        # A04 includes exact episode ancestry; B and A root lists are metadata.
        wrapped=document.get('spec',document)
        for key in ['roots','evaluation_roots']:
            if isinstance(wrapped,dict) and key in wrapped:harvest(wrapped[key],'$.'+('spec.' if 'spec' in document else '')+key,rel)
    ledger=Path(ledger_path)
    require(ledger.resolve().is_relative_to(Path(project).resolve()),'Ledger outside project')
    ledger_body=ledger.read_bytes();indexed={r['path']:r for r in csv.DictReader(io.StringIO(ledger_body.decode('utf-8-sig')))}
    a03={}
    for rel in ACCEPTANCES:
        require(rel in indexed,'A03 acceptance missing from locked ledger')
        _,body=pinned(project,indexed[rel]);pins.append(dict(path=rel,bytes=len(body),sha256=indexed[rel]['sha256'],selectors=['$.result.roots[*]']))
        # Do not traverse result.episodes or root truth/outcome fields.
        rows=json.loads(body)['result']['roots'];merge_a03(a03,rows)
    require(len(a03)==24,'Expected24 consistent materialized A03 roots')
    for value in a03.values():
        physical('A03_NATIVE_PHYSICAL_RESET_SHA256','result.roots.physical_root_sha256',value['physical_root_sha256'])
        physical('A03_RESET_OBSERVATION_NPZ_FILE_SHA256','result.roots.snapshot_sha256',value['snapshot_sha256'])
        seeds('$.result.roots[*].reset_seed',value['reset_seed'],'A03_ACCEPTANCE_UNION')
    require(unknown==['2036103200/home/24_7101','2036103204/home/24_7101'],'Both preserved ACT UNKNOWN IDs required')
    typed={role:merge_ranges([(lo,hi) for rr,lo,hi,_,_ in seed_records if rr==role]) for role in
           ['RESET_SEED_EXPLICIT','POLICY_OR_TRAINING_RNG','UNRESOLVED_PARAMETER']}
    result=dict(schema='ab-a-next-static-exclusion-union-v1',status='STATIC_IDENTITY_UNION_NOT_INPUTS_PINNED',
        sources=pins,ledger=dict(path=relative_path(ledger,project),bytes=len(ledger_body),sha256=hashlib.sha256(ledger_body).hexdigest()),
        typed_seed_ranges=typed,seed_provenance=[dict(role=r,low=lo,high=hi,source=s,field=f) for r,lo,hi,s,f in sorted(seed_records)],
        physical_hash_unions=[dict(namespace=ns,key_encoding=enc,count=len(v),values=sorted(v)) for (ns,enc),v in sorted(hashes.items())],
        declared_root_records=[dict(source=s,field=f,**r) for (s,f),r in root_records.items()],
        a03_actual_identities=[a03[k] for k in sorted(a03)],preserved_UNKNOWN_ids=unknown,unresolved_selectors=unresolved,
        allphysicalcomplete=False,new_root_ids_selected=False,new_sample_size_selected=False,
        remaining_gaps=['Cross-namespace physical digest equivalence unverified','Historical/teacher unregistered exposures unknown',
                        'Generic seed/base/count/max_probe fields do not establish reset identities',
                        'Descendant ancestor completeness outside pinned metadata unresolved','No new candidate physical deduplication performed'],
        model_loads=0,native_calls=0,provider_calls=0)
    # Provenance for repeated registry entries is indexed by field; no numeric
    # union is interpreted as independent physical-state coverage.
    origin_paths=sorted({s for _,_,_,s,_ in seed_records}|{s for s,_ in root_records})
    origin_index={s:i for i,s in enumerate(origin_paths)}
    result['provenance_sources']=origin_paths
    grouped={}
    for r,lo,hi,s,f in seed_records:
        key=(r,s,re.sub(r'\[[0-9]+\]','[*]',f));grouped.setdefault(key,[]).append((lo,hi))
    result['seed_provenance']=[dict(role=r,source_index=origin_index[s],field=f,ranges=merge_ranges(v)) for (r,s,f),v in sorted(grouped.items())]
    deduplicated={}
    for (s,f),r in root_records.items():
        key=json.dumps(r,sort_keys=True,separators=(',',':'))
        item=deduplicated.setdefault(key,dict(identity=r,origins=[]))
        item['origins'].append([origin_index[s],f])
    result['declared_root_records']=list(deduplicated.values())
    require(len(json.dumps(result,separators=(',',':')).encode())<160*1024,'Static identity union exceeds160KiB')
    return result
