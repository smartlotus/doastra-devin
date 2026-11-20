"""Inspect frozen dependency bytes and qualify only the reset's RNG/pose layer."""
import hashlib
import io
import json
from pathlib import Path,PurePosixPath
import re
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile


def require(value,message):
    if not value:raise ValueError(message)


def sha(body):return hashlib.sha256(body).hexdigest()


def safe_name(name):
    path=PurePosixPath(name)
    require(isinstance(name,str) and name and not path.is_absolute() and '..' not in path.parts and '\\' not in name,'Unsafe archive member')
    return path


def exact_file(name,pin,parent_run=None):
    matches=[]
    for path in Path('/kaggle/input').rglob(name):
        if parent_run is not None and path.parts[-2]!=parent_run:continue
        if path.is_file() and path.stat().st_size==pin['bytes'] and sha(path.read_bytes())==pin['sha256']:matches.append(path)
    require(len(matches)==1,'One exact frozen input file required')
    return matches[0]


def lock_version(body,name):
    rows=re.findall(r'^'+re.escape(name)+r'==([0-9A-Za-z.+_-]+)(?=\s|$)',body.decode(),flags=re.M|re.I)
    require(len(rows)<=1,'Ambiguous frozen dependency version')
    return rows[0] if rows else None


def wheel_sources(body,package):
    with zipfile.ZipFile(io.BytesIO(body)) as archive:
        names=archive.namelist();require(len(names)==len(set(names)),'Duplicate wheel member')
        metadata,=[n for n in names if n.endswith('.dist-info/METADATA')]
        text=archive.read(metadata).decode();version=re.findall(r'^Version: (.+)$',text,re.M)
        name=re.findall(r'^Name: (.+)$',text,re.M)
        require(name==[package] and len(version)==1,'Frozen wheel metadata differs')
        wanted=['gymnasium/core.py','gymnasium/utils/seeding.py'] if package=='gymnasium' else []
        return version[0],{n:archive.read(n).decode() for n in wanted}


def native_assets(path,pin,deadline):
    require(path.stat().st_size==pin['bytes'] and sha(path.read_bytes())==pin['sha256'],'Frozen native overlay differs')
    with tarfile.open(path,'r:') as archive:
        members=archive.getmembers();require(0<len(members)<=256,'Native overlay member bound')
        indexed={}
        for member in members:
            safe_name(member.name)
            require(member.isfile() and member.name not in indexed and member.size<=40*1024**2,'Unexpected native overlay member')
            indexed[member.name]=member
        body=archive.extractfile(indexed['manifest.json']).read()
        require(sha(body)==pin['manifest_sha256'],'Frozen native manifest differs')
        manifest=json.loads(body);assets={};inventory=[]
        for row in manifest['assets']:
            require(time.monotonic()<deadline,'Native dependency inspection deadline')
            name=row['path'];safe_name(name);require(name not in assets and name in indexed,'Native asset identity differs')
            raw=archive.extractfile(indexed[name]).read()
            require(len(raw)==row['bytes'] and sha(raw)==row['sha256'],'Native dependency bytes differ')
            inventory.append(dict(name=name,bytes=len(raw),sha256=sha(raw)))
            if name=='requirements.lock' or Path(name).name.lower().startswith(('numpy-','gymnasium-')):assets[name]=raw
            else:assets[name]=None
        return manifest,assets,inventory


def choose_wheel(package,base_body,base_lock,native,native_lock):
    base_version=lock_version(base_lock,package);require(base_version is not None,'Training lock dependency missing')
    version,sources=wheel_sources(base_body,package);require(version==base_version,'Training wheel/lock differ')
    override=lock_version(native_lock,package)
    if override is None:return base_body,version,sources,'training'
    wheels=[(n,b) for n,b in native.items() if Path(n).name.lower().startswith(package+'-') and n.endswith('.whl')]
    require(len(wheels)==1,'One exact native override wheel required')
    _,body=wheels[0];version,sources=wheel_sources(body,package)
    require(version==override,'Native override wheel/lock differ')
    return body,version,sources,'native_override'


def unpack_numpy(body,directory):
    with zipfile.ZipFile(io.BytesIO(body)) as archive:
        rows=archive.infolist();require(len(rows)<=4096 and sum(r.file_size for r in rows)<=180*1024**2,'NumPy extraction bound')
        for row in rows:
            safe_name(row.filename)
            require((row.external_attr>>16)&0o170000 != 0o120000,'Wheel symlink refused')
        archive.extractall(directory)


def run(work,pins,deadline):
    work=Path(work);base_pin=pins['training_manifest'];base=exact_file('manifest.json',base_pin)
    manifest=json.loads(base.read_bytes());rows={r['relative_path']:r for r in manifest['assets']}
    selected={}
    for key,name in pins['training_assets'].items():
        row=rows[name];path=base.parent.joinpath(*safe_name(name).parts);body=path.read_bytes()
        require(len(body)==row['size_bytes'] and sha(body)==row['sha256'],'Frozen training dependency differs')
        selected[key]=body
    native_path=exact_file('native.tar.bin',pins['native_overlay'])
    native_manifest,native,inventory=native_assets(native_path,pins['native_overlay'],deadline)
    raw_lock=native['requirements.lock'];namespace={}
    exec(pins['native_lock_function'],namespace)
    derived=namespace['native_lock_without_fsspec'](raw_lock.decode()).encode()
    require(all(lock_version(raw_lock,n)==lock_version(derived,n) for n in ('numpy','gymnasium')),'Compatibility transform changed RNG dependencies')
    gym,gym_version,gym_sources,gym_origin=choose_wheel('gymnasium',selected['gymnasium'],selected['lock'],native,derived)
    numpy,numpy_version,_,numpy_origin=choose_wheel('numpy',selected['numpy'],selected['lock'],native,derived)
    table_pin=pins['configuration_parent']['table'];table=exact_file('CONFIG_BRIDGE_RECORDS.json',table_pin,pins['configuration_parent']['run_id'])
    source=exact_file('RESET_ENV_SOURCES.json',pins['source_parent']['result'],pins['source_parent']['run_id']);source=json.loads(source.read_bytes())
    env_rows=[r for n,r in source['selected_sources'].items() if n.endswith('/env_gym_ee.py')]
    require(len(env_rows)==1 and env_rows[0]['sha256']==pins['environment_sha256'],'Frozen reset source differs')
    env=env_rows[0]['source_utf8'];xml=source['selected_sources']['environment/model/human_env.xml']['source_utf8']
    require(sha(env.encode())==pins['environment_sha256'] and sha(xml.encode())==pins['scene_sha256'],'Frozen source text differs')
    witnesses=dict(gymnasium_sources=gym_sources,PushT_source=env,scene_xml=xml,
        training_lock=selected['lock'].decode(),native_lock=raw_lock.decode(),derived_native_lock=derived.decode(),
        native_manifest=native_manifest,native_inventory=inventory,
        selected=dict(gymnasium=dict(version=gym_version,origin=gym_origin,bytes=len(gym),sha256=sha(gym)),numpy=dict(version=numpy_version,origin=numpy_origin,bytes=len(numpy),sha256=sha(numpy))))
    body=(json.dumps(witnesses,separators=(',',':'))+'\n').encode();require(len(body)<=256*1024,'Compact source witness bound')
    (work/'FROZEN_RNG_SOURCES.json').write_bytes(body)
    with tempfile.TemporaryDirectory(prefix='pinned-numpy-rng-') as temporary:
        directory=Path(temporary)/'numpy';directory.mkdir();unpack_numpy(numpy,directory)
        result_file=Path(temporary)/'result.json'
        seconds=min(60,max(1,int(deadline-time.monotonic())))
        process=subprocess.run([sys.executable,'-I','-B',str(work/'frozen_rng_worker.py'),str(directory),str(work/'FROZEN_RNG_SOURCES.json'),str(table),str(result_file)],capture_output=True,timeout=seconds)
        require(process.returncode==0,'Frozen RNG isolated worker failed: '+process.stderr.decode(errors='replace')[-350:])
        result=json.loads(result_file.read_bytes())
    require(result['numpy_version']==numpy_version and result['count']==104 and result['all_original_configurations_match'],'Frozen RNG configuration qualification failed')
    records=result.pop('records');(work/'FROZEN_RNG_RECORDS.json').write_text(json.dumps(dict(rows=records),separators=(',',':'))+'\n')
    result.update(schema='ab-a-next-frozen-RNG-source-and-numeric-qualification-v1',status='FROZEN_RNG_POSE_LAYER_QUALIFIED_FOR_RETAINED_HOME_CONTEXT',
        selected=witnesses['selected'],native_overlay_assets_verified=len(inventory),native_overlay_asset_bytes=sum(r['bytes'] for r in inventory),
        native_compatibility_transform_preserves_numpy_gymnasium=True,training_manifest_sha256=base_pin['sha256'],native_manifest_sha256=pins['native_overlay']['manifest_sha256'],
        environment_sha256=pins['environment_sha256'],scene_sha256=pins['scene_sha256'],
        source_member_hashes={n:sha(s.encode()) for n,s in gym_sources.items()},
        qualified_scope='Home-target seed-to-qpos/target RNG and pose-assignment layer with exact frozen NumPy/Gym/reset sources; native calls stubbed',
        stubbed_native_functions=['mj_resetDataKeyframe','mj_forward'],observation_rendering_stubbed=True,Gym_error_type_stubbed=True,
        actual_native_restore_qualified=False,prospective_candidate_admission_complete=False,
        inputs_pinned=False,native_calls=0,model_loads=0,renders=0,policy_queries=0,optimizer_updates=0,new_Y_labels=0,automatic_replay=False)
    return result
