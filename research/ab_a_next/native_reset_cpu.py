"""Stage byte-pinned cloud inputs, then qualify104 retained resets in one subprocess."""
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile

try:
    from . import frozen_rng_cpu as frozen
    from .native_reset_worker import CallLedger,LIBRARY_SHA256,publish
except ImportError:
    import frozen_rng_cpu as frozen
    from native_reset_worker import CallLedger,LIBRARY_SHA256,publish

PACKAGES=('mujoco','numpy','absl-py','etils','glfw','pyopengl','importlib-resources','fsspec','typing-extensions','zipp')
OPTIONAL_BACKPORTS=('importlib-resources',)


def require(value,message):
    if not value:raise ValueError(message)


def sha(body):return hashlib.sha256(body).hexdigest()


def canonical(name):return re.sub('[-_.]+','-',name).lower()


def check_time(deadline):require(time.monotonic()<deadline,'Native reset cloud preparation deadline exceeded')


def worker_timeout(pins,deadline):
    cap=pins.get('isolated_worker_seconds',90)
    require(type(cap) is int and 0<cap<=180,'Finite isolated native worker cap required')
    check_time(deadline)
    return min(cap,max(.01,deadline-time.monotonic()))


def pinned(path,pin,deadline):
    path=Path(path);require(path.is_file() and not path.is_symlink() and path.stat().st_size==pin['bytes'],'Pinned input size differs')
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        while block:=stream.read(1024**2):check_time(deadline);digest.update(block)
    require(digest.hexdigest()==pin['sha256'],'Pinned input bytes differ')
    return path


def wheel_identity(body):
    with zipfile.ZipFile(io.BytesIO(body)) as archive:
        names=archive.namelist();metadata=[n for n in names if n.endswith('.dist-info/METADATA')]
        require(len(names)==len(set(names)) and len(metadata)==1,'Wheel metadata/member identity differs')
        text=archive.read(metadata[0]).decode()
        name=re.findall(r'^Name: (.+)$',text,re.M);version=re.findall(r'^Version: (.+)$',text,re.M)
        require(len(name)==len(version)==1,'Wheel identity missing')
        return canonical(name[0]),version[0].strip()


def lock_version(body,package):
    matches=[version for name,version in re.findall(r'^([A-Za-z0-9_.-]+)==([^\s\\]+)',body,re.M) if canonical(name)==canonical(package)]
    require(len(matches)<=1,'Ambiguous dependency lock')
    return matches[0] if matches else None


def select_wheels(training,native,witness,deadline):
    """Use accepted effective native lock; fsspec retains its training version."""
    base_lock=training['lock'].decode();native_lock=native['requirements.lock'].decode()
    require(base_lock==witness['training_lock'] and native_lock==witness['native_lock'],'Accepted effective lock source differs')
    derived=witness['derived_native_lock']
    raw={canonical(n):v for n,v in re.findall(r'^([A-Za-z0-9_.-]+)==([^\s\\]+)',native_lock,re.M)}
    effective={canonical(n):v for n,v in re.findall(r'^([A-Za-z0-9_.-]+)==([^\s\\]+)',derived,re.M)}
    require(effective=={n:v for n,v in raw.items() if n!='fsspec'},'Accepted compatibility transform must remove only fsspec')
    candidates={'training':{},'native_override':{}}
    for origin,assets in (('training',training),('native_override',native)):
        for name,body in assets.items():
            if not name.endswith('.whl'):continue
            check_time(deadline);package,version=wheel_identity(body)
            require(package not in candidates[origin],'Duplicate dependency wheel package')
            candidates[origin][package]=(name,body,version)
    selected={};inventory=[]
    for package in PACKAGES:
        override=lock_version(derived,package)
        origin='native_override' if override is not None else 'training'
        version=override if override is not None else lock_version(base_lock,package)
        # CP313 uses stdlib importlib.resources; do not invent an unregistered
        # backport requirement. A declared backport still needs its pinned wheel.
        if version is None and package in OPTIONAL_BACKPORTS:continue
        require(version is not None and package in candidates[origin],'Locked native reset dependency unavailable: '+package)
        name,body,actual=candidates[origin][package];require(actual==version,'Selected dependency wheel/lock differ')
        selected[package]=body;inventory.append(dict(package=package,version=actual,origin=origin,name=name,bytes=len(body),sha256=sha(body)))
        if package in ('numpy',):
            prior=witness['selected'][package];require(actual==prior['version'] and len(body)==prior['bytes'] and sha(body)==prior['sha256'],
                'Accepted RNG dependency selection differs')
    require(next(r for r in inventory if r['package']=='numpy')['version']=='2.2.6'
        and next(r for r in inventory if r['package']=='mujoco')['version']=='3.3.7','Fixed native reset versions differ')
    require(next(r for r in inventory if r['package']=='fsspec')['origin']=='training','Training fsspec precedence required')
    return selected,inventory


def unpack_wheel(body,directory,deadline):
    directory=Path(directory)
    with zipfile.ZipFile(io.BytesIO(body)) as archive:
        rows=archive.infolist();require(len(rows)<=4096 and sum(r.file_size for r in rows)<=180*1024**2,'Wheel extraction bound exceeded')
        require(len(rows)==len({r.filename for r in rows}),'Duplicate wheel members')
        for row in rows:
            frozen.safe_name(row.filename)
            require((row.external_attr>>16)&0o170000!=0o120000,'Wheel symlink refused')
            destination=directory.joinpath(*Path(row.filename).parts)
            require(destination.resolve().is_relative_to(directory.resolve()),'Wheel extraction escape')
            if not row.is_dir():require(not destination.exists(),'Wheel package file collision')
        for row in rows:
            check_time(deadline);destination=directory.joinpath(*Path(row.filename).parts)
            if row.is_dir():destination.mkdir(parents=True,exist_ok=True)
            else:destination.parent.mkdir(parents=True,exist_ok=True);destination.write_bytes(archive.read(row))


def overlay_assets(path,pin,deadline):
    pinned(path,pin,deadline)
    with tarfile.open(path,'r:') as archive:
        members=archive.getmembers();require(0<len(members)<=256,'Native overlay member bound')
        indexed={}
        for entry in members:
            frozen.safe_name(entry.name)
            require(entry.isfile() and entry.name not in indexed and entry.size<=40*1024**2,'Native overlay member identity differs')
            indexed[entry.name]=entry
        body=archive.extractfile(indexed['manifest.json']).read()
        require(sha(body)==pin['manifest_sha256'],'Native overlay manifest differs')
        manifest=json.loads(body);assets={};seen=set();inventory=[]
        for row in manifest['assets']:
            check_time(deadline);name=row['path'];frozen.safe_name(name)
            require(name not in seen and name in indexed,'Native asset missing/duplicate');seen.add(name)
            raw=archive.extractfile(indexed[name]).read()
            require(len(raw)==row['bytes'] and sha(raw)==row['sha256'],'Native overlay asset bytes differ')
            inventory.append(dict(name=name,bytes=len(raw),sha256=sha(raw)))
            if name=='requirements.lock' or name.endswith('.whl'):assets[name]=raw
        require(set(indexed)==seen|{'manifest.json'},'Native overlay unindexed member')
    return assets,inventory


def stage_packet(path,pin,manifest_body,manifest_pin,directory,witness,deadline):
    pinned(path,pin,deadline)
    require(len(manifest_body)==manifest_pin['bytes'] and sha(manifest_body)==manifest_pin['sha256'],'Native packet manifest differs')
    require(pin.get('manifest_sha256',manifest_pin['sha256'])==manifest_pin['sha256'],'Packet manifest pin differs')
    manifest=json.loads(manifest_body);require(manifest['packet']=={k:pin[k] for k in ('bytes','sha256')},'Native packet binding differs')
    indexed=manifest['files'];seen=set();inventory=[]
    with tarfile.open(path,'r|') as archive:
        for entry in archive:
            check_time(deadline);frozen.safe_name(entry.name)
            require(entry.isfile() and entry.name not in seen and entry.name in indexed,'Native packet member identity differs')
            row=indexed[entry.name];require(entry.size==row['bytes'] and entry.size<=40*1024**2,'Native packet member size differs')
            seen.add(entry.name);digest=hashlib.sha256();output=None
            if entry.name.startswith('environment/'):
                destination=Path(directory).joinpath(*frozen.safe_name(entry.name).parts)
                destination.parent.mkdir(parents=True,exist_ok=True);output=destination.open('xb')
            try:
                with archive.extractfile(entry) as source:
                    while block:=source.read(1024**2):
                        check_time(deadline);digest.update(block)
                        if output is not None:output.write(block)
            finally:
                if output is not None:output.close()
            require(digest.hexdigest()==row['sha256'],'Native packet member bytes differ')
            inventory.append(dict(name=entry.name,**row))
    require(seen==set(indexed),'Native packet members missing')
    scene=Path(directory)/'environment/model/human_env.xml';env=Path(directory)/'environment/src/env_gym_ee.py'
    require(scene.read_bytes()==witness['scene_xml'].encode() and env.read_bytes()==witness['PushT_source'].encode(),
        'Accepted RNG witness and exact environment packet differ')
    return scene,inventory


def stage_training(base,deadline):
    manifest=json.loads(base.read_bytes());assets={};inventory=[]
    wanted=set(PACKAGES)|{'gymnasium'}
    for row in manifest['assets']:
        name=row['relative_path'];frozen.safe_name(name)
        package=canonical(Path(name).name.split('-')[0])
        if name!='linux_requirements.lock' and not (name.endswith('.whl') and package in wanted):continue
        pin=dict(bytes=row['size_bytes'],sha256=row['sha256']);path=base.parent.joinpath(*frozen.safe_name(name).parts)
        pinned(path,pin,deadline);body=path.read_bytes()
        key='lock' if name=='linux_requirements.lock' else name
        require(key not in assets,'Duplicate selected training asset');assets[key]=body;inventory.append(dict(name=name,**pin))
    require('lock' in assets,'Training lock missing')
    return assets,inventory


def failure_summary(work,error,stage,started):
    """Use the last committed worker ledger, including uncertain charged calls."""
    work=Path(work);progress=json.loads((work/'NATIVE_RESET_PROGRESS.json').read_bytes())
    progress.update(status='NATIVE_RESET_FAILED_OR_PARTIAL',driver_stage=stage,
        driver_error=dict(type=type(error).__name__,message=str(error)[:400]),active_seconds=time.monotonic()-started,
        attempted_incomplete_calls=progress['native_calls']-progress['native_api_completed'],
        worker_may_have_been_interrupted=(stage=='isolated_worker'),automatic_replay=False)
    # A timeout may interrupt replacement of the next record snapshot. Preserve
    # the last complete one; overwrite only its pending staging file, not data.
    records=json.loads((work/'NATIVE_RESET_RECORDS.json').read_bytes())
    publish(work/'NATIVE_RESET_RECORDS.json',records)
    publish(work/'NATIVE_RESET_PROGRESS.json',progress);publish(work/'NATIVE_RESET_AUDIT.json',progress)
    return progress


def run(work,pins,deadline,*,table_path=None,worker_script='native_reset_worker.py'):
    work=Path(work)
    require(not any((work/n).exists() for n in ('NATIVE_RESET_PROGRESS.json','NATIVE_RESET_RECORDS.json','NATIVE_RESET_AUDIT.json')),
        'Existing native reset attempt retained; automatic replay forbidden')
    ledger=CallLedger(work,deadline);started=time.monotonic();stage='verify_inputs'
    try:
        require(Path.cwd().resolve()==Path('/kaggle/working'),'Native reset driver requires cloud working directory')
        require(pins['library_sha256']==LIBRARY_SHA256,'Explicit native library pin required')
        witness_pin=pins['source_parent']['result']
        witness_path=frozen.exact_file(witness_pin.get('name','FROZEN_RNG_SOURCES.json'),witness_pin,pins['source_parent']['run_id'])
        if table_path is None:
            table_pin=pins['configuration_parent']['table']
            table_path=frozen.exact_file(table_pin.get('name','CONFIG_BRIDGE_RECORDS.json'),table_pin,pins['configuration_parent']['run_id'])
        witness=json.loads(witness_path.read_bytes());table=json.loads(table_path.read_bytes())
        count=104 if worker_script=='native_reset_worker.py' else pins['expected_states']
        require(len(table['rows'])==len({r['reset_seed'] for r in table['rows']})==count,'Exact unique frozen reset table required')
        base=frozen.exact_file('manifest.json',pins['training_manifest']);training,training_inventory=stage_training(base,deadline)
        overlay=frozen.exact_file('native.tar.bin',pins['native_overlay']);native,overlay_inventory=overlay_assets(overlay,pins['native_overlay'],deadline)
        wheels,selection=select_wheels(training,native,witness,deadline)
        ledger.value.update(selected_dependencies=selection,training_inventory=training_inventory,
            native_overlay_inventory=overlay_inventory,fsspec_training_precedence=True,
            undeclared_optional_backports_not_staged=[p for p in OPTIONAL_BACKPORTS if p not in wheels])
        ledger.flush()
        packet=frozen.exact_file('NATIVE_PACKET.tar.bin',pins['native_packet'])
        manifest_body=(work/'NATIVE_MANIFEST.json').read_bytes()
        stage='temporary_staging'
        with tempfile.TemporaryDirectory(prefix='pinned-native-reset-') as temporary:
            temporary=Path(temporary);site=temporary/'site';site.mkdir();scene_root=temporary/'scene';scene_root.mkdir()
            for body in wheels.values():unpack_wheel(body,site,deadline)
            library=site/'mujoco/libmujoco.so.3.3.7'
            require(library.is_file() and sha(library.read_bytes())==LIBRARY_SHA256,'Staged MuJoCo library bytes differ')
            scene,packet_inventory=stage_packet(packet,pins['native_packet'],manifest_body,pins['native_packet_manifest'],scene_root,witness,deadline)
            input_verification=dict(packet_members=packet_inventory,
                packet_sha256=pins['native_packet']['sha256'],manifest_sha256=sha(manifest_body),
                source_parent=pins['source_parent'],configuration_parent=pins['configuration_parent'],
                count=count,library_sha256=LIBRARY_SHA256,automatic_replay=False)
            check_time(deadline);stage='isolated_worker'
            environment={k:v for k,v in os.environ.items() if k in ('PATH','HOME','LANG','LC_ALL','TMPDIR','SYSTEMROOT')}
            environment.update(MUJOCO_GL='disable',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
            process=subprocess.run([sys.executable,'-I','-B',str(work/worker_script),str(site),str(witness_path),str(table_path),
                str(scene),str(work),str(deadline),LIBRARY_SHA256],env=environment,capture_output=True,timeout=worker_timeout(pins,deadline))
            # stderr can include environment-dependent details; preserve only bounded type/return code here.
            require(process.returncode==0,'Isolated native reset worker failed;returncode='+str(process.returncode))
        result=json.loads((work/'NATIVE_RESET_AUDIT.json').read_bytes())
        result.update(schema='ab-a-next-native-reset-audit-v1',active_seconds=time.monotonic()-started,staged_wheels=len(selection),
            native_overlay_assets_verified=len(overlay_inventory),native_packet_members_verified=len(packet_inventory),
            selected_dependencies=selection,training_inventory=training_inventory,native_overlay_inventory=overlay_inventory,
            input_verification=input_verification,fsspec_training_precedence=True,
            isolated_cloud_subprocess=True,temporary_site_cleaned=True,no_global_install=True,no_network=True)
        publish(work/'NATIVE_RESET_AUDIT.json',result)
        return result
    except Exception as error:
        # Worker already persisted attempts before every call. Never replace them with zeros.
        return failure_summary(work,error,stage,started)
