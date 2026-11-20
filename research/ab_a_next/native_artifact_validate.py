"""Independent stdlib audit of a complete native qualification archive.

Runs in the cloud publisher on actual archive bytes. Local callers validate
compact metadata only. This module executes no model, simulator or archived code.
"""
import ast
import base64
import gzip
import hashlib
import io
import json
import lzma
import math
from pathlib import PurePosixPath
import re
import struct
import tarfile
import zipfile

import native_qualification as q
import sequence_protocol as p

MAX_BYTES=512*1024**2
MAX_MEMBERS=640
RESULT='NATIVE_QUALIFICATION_RESULT.json'


def require(value,message):
    if not value:raise ValueError(message)


def sha(body):return hashlib.sha256(body).hexdigest()


def identity(value):return sha(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode())


def indexed(archive,run_id):
    require(set(archive)=={'name','bytes','sha256','files'} and re.fullmatch('[a-f0-9]{64}',archive['sha256'])
        and archive['name']==f"doastra_{run_id}_{archive['sha256'][:16]}.tar.gz"
        and type(archive['bytes'])is int and 0<archive['bytes']<=MAX_BYTES,'Archive identity/bound differs')
    rows=archive['files'];require(type(rows)is list and 2<=len(rows)<=MAX_MEMBERS,'Archive member count exceeds bound')
    out={}
    for row in rows:
        require(type(row)is dict and set(row)=={'name','bytes','sha256'},'Invalid member proof')
        name=row['name'];require(isinstance(name,str) and 0<len(name)<=240,'Invalid member name')
        parts=PurePosixPath(name)
        require(not parts.is_absolute() and name==parts.as_posix() and all(p not in ('.','..','') for p in name.split('/'))
            and re.fullmatch('[A-Za-z0-9_./-]+',name) and name not in out,'Unsafe/duplicate member name')
        require(type(row['bytes'])is int and 0<=row['bytes']<=128*1024**2
            and isinstance(row['sha256'],str) and re.fullmatch('[a-f0-9]{64}',row['sha256']),'Invalid member size/digest')
        if name.endswith(('.json','.jsonl.gz')):require(row['bytes']<=256*1024,'Compact native record exceeds bound')
        out[name]=row
    require(sum(r['bytes'] for r in rows)<=MAX_BYTES and {'ATTEMPT.json',RESULT}<=out.keys(),'Missing/boundless native archive')
    return out


def validate_result(result,spec):
    require(result['run_id']==spec['run_id'] and result['binding']==spec['binding'] and result['automatic_replay'] is False
        and result['native_qualified'] is False and result['new_Y_labels']==result['optimizer_updates']==0,
        'Native compact result identity or forbidden work differs')
    require(result['status'] in {'NATIVE_ENGINEERING_REPLAY_COMPUTED','NATIVE_QUALIFICATION_INCOMPLETE'},'Unknown native disposition')
    seconds=result['active_seconds']
    require(type(seconds)in (int,float) and math.isfinite(seconds) and seconds>=0,'Invalid active cost')
    units=q.planned_units(spec['qualification'])
    require(len(result['units'])==len(units) and all(all(row[k]==u[k] for k in ('order','cut','arm','mode'))
        for row,u in zip(result['units'],units)),'Native unit order/scope differs')
    if result['status']=='NATIVE_ENGINEERING_REPLAY_COMPUTED':
        require(seconds<=spec['active_seconds'] and result['cloud_failure'] is None
            and result['failed_order'] is None and result['actual_cloud_driver_complete'] is True
            and result['native_execution_comparison_pass'] is True,'Incomplete native execution cannot pass')
        counts=result['cumulative_counts'];require(counts==dict(controls=288,physics_steps=14400,resets=0,renders=328,
            restores=40,active_queries=24,shadow_queries=0,optimizer_updates=0,capture_controls=0,branch_controls=288),
            'Full qualification operation counts differ')
    return result['status']=='NATIVE_ENGINEERING_REPLAY_COMPUTED'


def npy(stream):
    require(stream.read(6)==b'\x93NUMPY','Unexpected NPY magic')
    version=stream.read(2);require(version in (b'\x01\x00',b'\x02\x00'),'Unexpected NPY version')
    width=2 if version[0]==1 else 4;size=int.from_bytes(stream.read(width),'little');require(0<size<=65536,'NPY header exceeds bound')
    header=ast.literal_eval(stream.read(size).decode('latin1'))
    require(type(header)is dict and set(header)=={'descr','fortran_order','shape'} and header['fortran_order'] is False
        and type(header['shape'])is tuple and all(type(n)is int and n>=0 for n in header['shape']),'Unsafe NPY header')
    return header


def checkpoint_packet(body):
    """Check checkpoint metadata/history/integration bytes without NumPy/pickle."""
    required={'metadata','mjdata','integration','body_pos','body_quat','pending','joints','cam_top','cam_side'}
    fields={};blob=None
    with zipfile.ZipFile(io.BytesIO(body)) as archive:
        infos=archive.infolist();require(len(infos)==9 and {i.filename for i in infos}=={n+'.npy' for n in required},'Checkpoint packet fields differ')
        require(sum(i.file_size for i in infos)<=64*1024**2,'Checkpoint expanded bound exceeded')
        for item in infos:
            name=item.filename[:-4]
            with archive.open(item) as stream:
                header=npy(stream);digest=hashlib.sha256();data=bytearray();count=0
                while block:=stream.read(1024**2):
                    count+=len(block);digest.update(block)
                    if name!='mjdata':
                        require(count<=4*1024**2,'Checkpoint ordinary field bound exceeded');data.extend(block)
                if name=='mjdata':
                    require(header['descr']=='|u1' and header['shape']==(count,) and count>0,'Native blob shape differs')
                    blob=dict(bytes=count,sha256=digest.hexdigest())
                else:fields[name]=(header,bytes(data))
    header,body=fields['metadata'];require(header['shape']==() and re.fullmatch('<U[0-9]+',header['descr']), 'Checkpoint metadata encoding differs')
    require(len(body)==int(header['descr'][2:])*4,'Checkpoint metadata length differs')
    metadata=json.loads(body.decode('utf-32-le'));require(metadata['native_sha256']==blob['sha256'],'Checkpoint native byte digest differs')
    for key in ('integration','body_pos','body_quat','pending','joints'):
        h,b=fields[key];require(h['descr'] in ('<f8','<f4') and len(b)==math.prod(h['shape'])*(8 if h['descr']=='<f8' else 4),
            'Checkpoint numeric field differs')
    require(fields['joints'][0]['shape']==(2,5) and fields['joints'][0]['descr']=='<f8','Checkpoint joint history differs')
    for camera in ('cam_top','cam_side'):
        h,b=fields[camera];require(h['descr']=='|u1' and h['shape']==(2,224,224,3) and len(b)==2*224*224*3,'Checkpoint RGB shape differs')
    step=metadata['step'];serving=hashlib.sha256(b'ab-b-so100-history-v1\0'+f'{step-1},{step}\0'.encode());observation=hashlib.sha256()
    frame_bytes=224*224*3
    for i,control in enumerate((step-1,step)):
        frame=hashlib.sha256();observation.update(str(control).encode()+b':')
        for camera in ('cam_top','cam_side'):
            value=fields[camera][1][i*frame_bytes:(i+1)*frame_bytes];frame.update(value);observation.update(value)
        joints=fields['joints'][1][i*40:(i+1)*40];frame.update(joints);observation.update(joints);serving.update(frame.digest())
    require(serving.hexdigest()==metadata['input_sha256'],'Checkpoint serving input hash differs')
    def array_digest(name):
        h,b=fields[name];return identity(dict(dtype='float64' if h['descr']=='<f8' else 'float32',shape=list(h['shape']),bytes_sha256=sha(b)))
    return dict(metadata=metadata,observation_sha256=observation.hexdigest(),integration_sha256=array_digest('integration'),
        pending_sha256=array_digest('pending'),pending=fields['pending'],blob=blob)


def audit_archive(path,archive,spec):
    manifest=indexed(archive,spec['run_id'])
    with open(path,'rb') as stream:
        require(stream.seek(0,2)==archive['bytes'],'Native archive bytes differ');stream.seek(0)
        require(hashlib.file_digest(stream,'sha256').hexdigest()==archive['sha256'],'Native archive SHA differs')
    bodies={};seen=set()
    with tarfile.open(path,'r|gz') as source:
        for member in source:
            require(member.name in manifest and member.name not in seen and member.isfile()
                and member.size==manifest[member.name]['bytes'],'Native member inventory differs')
            seen.add(member.name);digest=hashlib.sha256();parts=[]
            keep=member.name.endswith(('.json','.jsonl.gz','.npz','.xz'))
            with source.extractfile(member) as stream:
                while block:=stream.read(1024**2):
                    digest.update(block)
                    if keep:parts.append(block)
            require(digest.hexdigest()==manifest[member.name]['sha256'],'Native archive member SHA differs')
            if keep:bodies[member.name]=b''.join(parts)
    require(seen==manifest.keys(),'Native archive member missing')
    def get(name):return json.loads(bodies[name])
    require(get('ATTEMPT.json')==spec,'Archived original spec differs')
    bundle=spec['source_bundle'];require(manifest[bundle['name']]['bytes']==bundle['bytes']
        and manifest[bundle['name']]['sha256']==bundle['sha256'],'Archived source bundle differs')
    decompressor=lzma.LZMADecompressor();raw=decompressor.decompress(bodies[bundle['name']],max_length=4*1024**2)
    require(decompressor.eof and not decompressor.unused_data,'Source bundle decompression bound exceeded')
    modules=json.loads(raw);require(modules.keys()==spec['modules'].keys(),'Frozen module inventory differs')
    require(all(sha(base64.b64decode(value))==spec['modules'][name] for name,value in modules.items()),'Frozen module bytes differ')
    result=get(RESULT);full=validate_result(result,spec)
    if not full:return dict(status='PARTIAL_NATIVE_PROCESS_ARCHIVE_VERIFIED',native_qualified=False,verified_members=len(seen),automatic_replay=False)
    root='/kaggle/working/'+spec['run_id']
    def relative(absolute):
        require(isinstance(absolute,str) and absolute.startswith(root+'/'),'Cloud evidence path escaped run')
        name=absolute[len(root)+1:];require(name in manifest,'Referenced native evidence missing');return name
    def trace(name):
        with gzip.GzipFile(fileobj=io.BytesIO(bodies[name])) as stream:
            data=stream.read(2*1024**2+1);require(len(data)<=2*1024**2,'Native trace expansion bound exceeded')
        return [json.loads(line) for line in data.splitlines()]
    counts={key:0 for key in result['cumulative_counts']};references={};process_ids=set();proofs=[]
    for unit in result['units']:
        case=f"cases/unit_{unit['order']:03d}";allrecords=[];workers=[]
        stages=('start',) if unit['mode']=='CONTINUOUS' else ('start','resume')
        require(len(unit['attempts'])==len(stages),'Missing native attempt')
        previous_terminal=None
        admission=next(r for r in spec['source_admission']['cuts'] if r['cut_id']==unit['cut']['cut_id'])
        source_meta=get('historical_inputs/'+admission['metadata']['name'])
        def plan(key):
            value=dict(source_meta['queue'][key]);value['actions']=tuple(tuple(x) for x in value['actions']);return p.Plan(**value)
        schedule=p.build_schedule(run_id=spec['run_id'],expected_source_id=unit['cut']['source_id'],cut=unit['cut']['control'],
            old=plan('old'),new=plan('new'),arm=unit['arm'],shared_post_query_rng_sha256=source_meta['cut_identity']['rng_sha256'],
            previous=p.PreviousAction(unit['cut']['source_id'],unit['cut']['control']-1,tuple(source_meta['features'][10:12])),
            native_previous_action_allowed=True)
        for stage,attempt in zip(stages,unit['attempts']):
            segment=f"workers/unit_{unit['order']:03d}_{stage}"
            request=get(segment+'/REQUEST.json');ready=get(segment+'/READY.json');gate=get(segment+'/OS_VERIFIED.json')
            returned=get(segment+'/RETURN.json');answer=get(segment+'/RESULT.json');ident=ready['identity']
            require(ready['request_sha256']==manifest[segment+'/REQUEST.json']['sha256']==answer['request_sha256']
                and ready['driver_sha256']==spec['modules']['qualification_process.py']==request['driver_sha256']
                and ident['source_sha256']==spec['modules']['native_qualification_worker.py']==request['source_sha256'],
                'Actual worker source/request binding differs')
            q.worker_identity(ident,spec['modules']['native_qualification_worker.py'])
            os_id={k:v for k,v in ident.items() if k not in ('source_sha256','evidence')}
            require(ident['evidence']==root+'/'+segment and gate==dict(status='OS_PROCESS_SOURCE_VERIFIED',ready=ready,actual_os_identity=os_id)
                and returned['os_identity']==os_id and returned['returncode']==0 and not returned['forced_exit']
                and answer['status']=='CHILD_RETURNED' and answer['identity']==ident,'OS worker proof differs')
            key=(ident['pid'],ident['os_creation_identity']);require(key not in process_ids,'Fresh worker identity reused');process_ids.add(key)
            payload=request['payload'];require(payload['unit']['cut']==unit['cut'] and payload['unit']['arm']==unit['arm']
                and payload['stage']==stage and payload['counts_before']==counts,'Worker input order/cumulative counts differ')
            for k,v in spec.items():require(payload['spec'][k]==v,'Bound child changed frozen spec: '+k)
            renderer=get(segment+'/RENDERER.json');require('NVIDIA' in renderer['vendor'],'Unqualified renderer')
            response=answer['payload'];require(response['budget_counts']==attempt['budget_counts']
                and response['terminal']==attempt['terminal'] and attempt['identity']==ident,'Attempt result binding differs')
            terminal=response['terminal'];delta=terminal['branch_costs']
            for k in counts:require(type(delta[k])is int and delta[k]>=0,'Invalid per-segment cost');counts[k]+=delta[k]
            require(counts==response['budget_counts']==terminal['cumulative_counts'] and terminal['schedule_digest']==schedule.digest
                and terminal['pending_budget_operation'] is None,'Ledger cumulative charge differs')
            journal=response['journal'];name=relative(journal['path']);require(name.startswith(case+'/')
                and all(manifest[name][k]==journal[k] for k in ('bytes','sha256')),'Journal pointer differs')
            rows=trace(name);require(rows[-1]==terminal,'Native terminal journal differs');allrecords+=rows
            if stage=='start' and unit['mode']!='CONTINUOUS':
                require(terminal['status']=='PAUSED','Expected native pause absent')
                partial=q.normalize_native(rows,unit['cut']['control'],complete=False)
                n=3 if unit['mode']=='STOP_AFTER_3' else 6
                require(len(partial['steps'])==n and partial['query_controls']==([] if n==3 else [unit['cut']['control']+6]),'Wrong native STOP boundary')
                cp=response['checkpoint_receipt'];cpname=relative(cp['path'])
                require(all(manifest[cpname][k]==cp[k] for k in ('bytes','sha256')),'Checkpoint receipt differs')
                proof=get(cpname);packet_name=str(PurePosixPath(cpname).parent/proof['checkpoint']['name'])
                require(proof['schema']=='ab-a-next-native-checkpoint-v2' and proof['binding']==spec['binding']
                    and proof['run_id']==spec['run_id'] and proof['budget_counts']==counts
                    and proof['schedule_digest']==schedule.digest and proof['cut_identity']==source_meta['cut_identity']
                    and all(manifest[packet_name][k]==proof['checkpoint'][k] for k in ('bytes','sha256')),'Checkpoint packet identity differs')
                packet=checkpoint_packet(bodies[packet_name]);metadata=packet['metadata']
                require(metadata['binding']==spec['binding'] and metadata['step']==proof['next_absolute_control']
                    and metadata['counters']==counts and metadata['input_sha256']==proof['input_sha256']
                    and packet['observation_sha256']==proof['observation_sha256'] and packet['integration_sha256']==proof['integration_sha256']
                    and packet['pending_sha256']==proof['pending_sha256'] and identity(metadata['query_rng'])==proof['query_rng_sha256'],
                    'Full checkpoint history/RNG/state proof differs')
                previous_terminal=terminal
            elif stage=='resume':
                require(payload['receipt']==previous_terminal['checkpoint_receipt'],'Resume did not consume exact paused checkpoint')
            workers.append(ident);proofs.append(dict(directory=segment,gate_sha256=manifest[segment+'/OS_VERIFIED.json']['sha256'],
                return_sha256=manifest[segment+'/RETURN.json']['sha256'],identity=ident))
        normalized=q.normalize_native(allrecords,unit['cut']['control'])
        for row,entry in zip(normalized['steps'][:6],schedule.entries):
            # Native execution casts the selected immediate target to float32;
            # compare that exact action without changing protocol semantics.
            expected=list(struct.unpack('<ff',struct.pack('<ff',*entry.action)))
            require(row['action']==expected,'Full-prefix executed source/lane action differs')
        key=(unit['cut']['cut_id'],unit['arm'])
        if unit['mode']=='CONTINUOUS':q.normalize_native(allrecords,unit['cut']['control']);references[key]=allrecords
        else:q.compare(references[key],allrecords,cut=unit['cut']['control'],start_identity=workers[0],resume_identity=workers[1],source_sha256=spec['modules']['native_qualification_worker.py'])
        require(unit['workers']==workers,'Reported worker sequence differs')
    require(counts==result['cumulative_counts']==get('BUDGET.json')['counts'] and get('BUDGET.json')['pending'] is None
        and proofs==result['process_proofs'] and len(proofs)==40,'Final budget/process inventory differs')
    for cut in spec['source_admission']['cuts']:
        for k in ('metadata','native'):
            pin=cut[k];require(all(manifest['historical_inputs/'+pin['name']][f]==pin[f] for f in ('bytes','sha256')),'Original admitted source was changed')
    return dict(status='NATIVE_ARCHIVE_EXECUTION_RECOMPUTED_PASS',native_qualified=False,verified_members=len(seen),
        compared_units=24,OS_verified_workers=40,complete_checkpoints=16,counts=counts,automatic_replay=False,
        durability_still_required=True,new_Y_labels=0)
