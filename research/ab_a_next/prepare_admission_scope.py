"""Freeze bounded metadata/source proofs for prospective exclusion geometry."""
import base64
import hashlib
import json
import lzma
from pathlib import Path

TASK=Path(__file__).resolve().parents[2];PROJECT=TASK.parents[1]
ENV='142a110df4dc6f30428bbe696123ead50c1c5cc2f60cfe4a4781dd9bc21a9284'
SCENE='bc51a5c52f53c5544fa700af6bb14244e98c5b7596c8dbd70cba981ae5dda77a'
LIBRARY='23841520ecf60ad648405674a757f260949f7cf6b44deb284398b9851b3f061d'
F3='plans/20261010_ensemble_split/CONTRACT.json'
F3_SHA='1a946a7cc9bc8dad5eb1576dd0b5bda1dcd0ab6bfc2d3e22fabb8f0270606014'


def sha(body):return hashlib.sha256(body).hexdigest()
def body(value):return (json.dumps(value,separators=(',',':'),sort_keys=True,allow_nan=False)+'\n').encode()


def hash_paths(value,expected,path=()):
    found=[]
    if value==expected:return [list(path)]
    if isinstance(value,dict):
        for key,item in value.items():found.extend(hash_paths(item,expected,path+(key,)))
    elif isinstance(value,list):
        for index,item in enumerate(value):found.extend(hash_paths(item,expected,path+(index,)))
    return found


def build():
    reservation_path='reports/ab_a_next/input_preparation/ROOT_FAMILY_RESERVATIONS_010.json'
    raw=(TASK/reservation_path).read_bytes()
    if sha(raw)!='39f935dc41835e0b8130428683cf9901b07b0f01c7bef5189ecbb05e9fba5eb5':raise ValueError('Current typed reservation identity differs')
    reservations=json.loads(raw);files={reservation_path:raw};pins=[];metadata={}
    for row in reservations['metadata_sources']+reservations['producer_sources']:
        value=(PROJECT/row['path']).read_bytes()
        if len(value)!=row['bytes'] or sha(value)!=row['sha256']:raise ValueError('Exact metadata/producer source differs')
        if row['path'] in files and files[row['path']]!=value:raise ValueError('Conflicting input source')
        files[row['path']]=value
        if 'key' in row:metadata[row['key']]=dict(pin={k:row[k] for k in ('path','bytes','sha256')},document=json.loads(value))
    f3=(PROJECT/F3).read_bytes()
    if sha(f3)!=F3_SHA:raise ValueError('Explicit F4-to-F3 contract bytes differ')
    f4=metadata['f4']['document']
    if f4['inputs']['f3_contract']!=F3_SHA or Path(f4['source_f3_contract']).resolve()!=(PROJECT/F3).resolve():raise ValueError('F4 indirect context edge differs')
    files[F3]=f3;metadata['f3']=dict(pin=dict(path=F3,bytes=len(f3),sha256=sha(f3)),document=json.loads(f3))
    pools=[]
    for pool in reservations['potential_pools']:
        item=dict(pool)
        if pool['label']=='default_development':
            item.update(projection_status='UNRESOLVED_CALLER_ENVIRONMENT',project_geometry=False,
                reason='Producer default binds a numeric reservation,not a specific historical caller/environment')
        else:
            key='f3' if pool['metadata']=='f4' else pool['metadata'];source=metadata[key]
            env_paths=hash_paths(source['document'],ENV);scene_paths=hash_paths(source['document'],SCENE)
            if not env_paths or not scene_paths:raise ValueError('Source-supported pool environment/scene proof missing')
            item.update(projection_status='SOURCE_SUPPORTED_POTENTIAL_HOME_POSE_EXCLUSION',project_geometry=True,
                context_source=source['pin'],environment_selectors=env_paths,scene_selectors=scene_paths,
                indirect_F4_F3_edge=(pool['metadata']=='f4'),actual_exposure_count_inferred=False,native_qualification_for_every_seed=False)
        pools.append(item)
    if len(pools)!=13 or sum(p['project_geometry'] for p in pools)!=12:raise ValueError('Exact12supported/1unresolved potential pools required')
    context=dict(task='SO100_PUSHT_HOME',environment_sha256=ENV,scene_sha256=SCENE,library_sha256=LIBRARY,
        numpy_version='2.2.6',mujoco_version='3.3.7',target_condition='HOME',native_packet_sha256='5cba33ae4118d741bd732335be5f6ea88a48045dc55852ef8c9928d3a774d863')
    blockers=[dict(id='DEFAULT_DEVELOPMENT_CALLER_CONTEXT',status='UNRESOLVED',description='20261301-20261501 stays numeric-only'),
        dict(id='ACT_48_GENERATOR_CONTEXT',status='UNRESOLVED',description='All48families andbothUNKNOWNs remain numerically reserved;no home projection assumed'),
        dict(id='B_NATIVE_LOADER_AND_CONDITION_APPLICATION',status='UNRESOLVED',description='B6assets match;exact seed/reset application not yet proved'),
        dict(id='OLDER_REGISTERED_RESET_CONTEXTS',status='UNRESOLVED',description='Older G/B and20310001/20320001 materialized families remain separately typed')]
    scope=dict(schema='ab-a-next-input-admission-source-scope-v1',status='BOUNDED_EXCLUSION_PREPARATION_NOT_SCIENTIFIC_INPUT_ADMISSION',context=context,
        reservation=dict(path=reservation_path,bytes=len(raw),sha256=sha(raw)),pools=pools,
        coverage=dict(declared_scope='A_DECLARED_HISTORICAL_SELECTION_AND_SHARED_POOLS',complete=False,blockers=blockers,
            global_teacher_or_unregistered_exposure='UNKNOWN',limitation_is_separate_from_declared_scope_coverage=True),
        preserved_UNKNOWN_ids=reservations['preserved_UNKNOWN_ids'],B_reserved_seeds=reservations['B_reserved_seeds'],
        actual_ACT_family_count=48,projection_is_conservative_not_an_execution_denominator=True,
        root_count=None,root_ids=None,formal_reset_seeds=None,budget=None,inputs_pinned=False,automatic_replay=False)
    files['ADMISSION_SCOPE.json']=body(scope)
    for name,value in files.items():pins.append(dict(name=name,bytes=len(value),sha256=sha(value)))
    capsule=lzma.compress(body({name:base64.b64encode(value).decode() for name,value in files.items()}))
    if len(capsule)>256*1024:raise ValueError('Bounded source capsule exceeds256KiB')
    return scope,capsule,pins


if __name__=='__main__':
    scope,capsule,pins=build()
    print(json.dumps(dict(source_files=len(pins),compressed_bytes=len(capsule),supported_pools=sum(p['project_geometry'] for p in scope['pools']),inputs_pinned=False)))
