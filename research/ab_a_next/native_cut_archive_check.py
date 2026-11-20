"""Cloud CPU inspection of historical NPZ packets; never restore MuJoCo.

The original archive and every member are verified before safe, bounded NPZ
decoding. Pixels stay in the cloud. Only identities and compact checks return.
"""
import hashlib
import io
import json
import tarfile
import time
import zipfile

import numpy as np

from cloud_journal_audit import read_archive


RUN='ab_a_a04_pair_20261111_002'
BINDING='ad535940bd6c10a25af87bf4291f2705395d31038bac66d5f48ce779fc6bc637'
ARCHIVE_SHA='b7655b48225894ad0447d84571207cca5a6cd53c4e6702058344225c5d43081a'
CODEC_SHA='5a58830010b41de6f5e3964855e73cb4e7e22d9535a6a1de64f5832cababd93d'
CAMERAS=('cam_top','cam_side')
JOINTS=('Rotation','Pitch','Elbow','Wrist_Pitch','Wrist_Roll')
KEYS={'metadata','mjdata','integration','body_pos','body_quat','pending','joints',*CAMERAS}


def require(value,message):
    if not value:raise ValueError(message)


def sha(body):return hashlib.sha256(body).hexdigest()


def identity(value):
    return sha(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode())


def decode(body,deadline=float('inf')):
    """Reject unbounded, duplicated or object-bearing ZIP/NPY members."""
    with zipfile.ZipFile(io.BytesIO(body)) as archive:
        files=archive.infolist()
        require(len(files)==len(KEYS) and {r.filename for r in files}=={k+'.npy' for k in KEYS},'NPZ fields differ')
        ordinary=[r for r in files if r.filename!='mjdata.npy']
        native,=[r for r in files if r.filename=='mjdata.npy']
        require(all(0<r.file_size<=16*1024**2 for r in ordinary) and sum(r.file_size for r in ordinary)<=32*1024**2
                and 0<native.file_size<=2*1024**3,'NPZ expanded byte bound exceeded')
        # MjData is opaque, often large even when its compressed NPZ is small.
        # Hash its actual uint8 payload without materializing it or unpickling.
        with archive.open(native) as stream:
            version=np.lib.format.read_magic(stream)
            require(version in ((1,0),(2,0)),'Unsupported native NPY header')
            reader=np.lib.format.read_array_header_1_0 if version==(1,0) else np.lib.format.read_array_header_2_0
            shape,fortran,dtype=reader(stream,max_header_size=65536)
            require(dtype==np.dtype('uint8') and len(shape)==1 and 0<shape[0]<=2*1024**3
                    and not fortran and native.file_size-stream.tell()==shape[0],'Native byte array header differs')
            digest=hashlib.sha256();count=0
            while block:=stream.read(1024**2):
                require(time.monotonic()<deadline,'CPU native blob stream deadline reached')
                digest.update(block);count+=len(block)
                require(count<=shape[0],'Native byte array exceeds header')
            require(count==shape[0],'Native byte array truncated')
            blob_proof=dict(bytes=count,sha256=digest.hexdigest(),verification='FULL_UINT8_STREAM_SHA256')
    with np.load(io.BytesIO(body),allow_pickle=False,max_header_size=65536) as packet:
        decoded={k:packet[k] for k in packet.files if k!='mjdata'}
    decoded['native_blob_proof']=blob_proof
    return decoded


def packet_check(body,meta,slot,serving,deadline=float('inf')):
    packet=decode(body,deadline);raw=packet['metadata']
    require(raw.shape==() and raw.dtype.kind in 'US','Native metadata scalar differs')
    native=json.loads(raw.item());cut=meta['cut_identity'];control=slot['control']
    require(native['schema']=='ab-b-so100-native-cut-v1' and native['binding']==BINDING
            and type(native['step']) is int and native['step']==control and native['horizon']==1000,
            'Original native binding/clock differs')
    require(sha(body)==cut['native_sha256'] and cut['slot']==slot,'Cut/native member identity differs')
    require(identity(meta['queue'])==cut['queue_sha256'] and identity(meta['rng'])==cut['rng_sha256']
            and identity(native['query_rng'])==cut['rng_sha256'],'Original queue/RNG binding differs')
    require(packet['native_blob_proof']['sha256']==native['native_sha256'],'Native blob digest differs')
    state=packet['integration']
    require(state.dtype==np.float64 and state.ndim==1 and state.size>0 and np.isfinite(state).all()
            and sha(np.ascontiguousarray(state).tobytes())==meta['integration_sha256'],'Integration bytes differ')
    for key,width in [('body_pos',3),('body_quat',4)]:
        a=packet[key]
        require(a.dtype==np.float64 and a.ndim==2 and a.shape[1]==width and np.isfinite(a).all(),'Geometry fields differ')
    require(packet['body_pos'].shape[0]==packet['body_quat'].shape[0]>0,'Geometry body count differs')
    pending=packet['pending'];old=meta['queue']['old'];new=meta['queue']['new'];age=control-old['queried_at']
    require(old['source_id']==new['source_id']==slot['source_id']==f"fte{slot['head']}"
            and new['queried_at']==new['available_at']==control
            and old['available_at']<=control and 0<age<6 and len(old['actions'])==len(new['actions'])==6,
            'Source plan clock differs')
    expected=np.asarray(meta['queue']['pending_old_xy'],dtype=np.float32)
    require(pending.dtype==np.float32 and pending.shape==(6-age,2) and np.isfinite(pending).all()
            and np.array_equal(pending,expected) and np.array_equal(pending,np.asarray(old['actions'][age:],dtype=np.float32)),
            'Unconsumed native queue differs')
    joints=packet['joints']
    require(joints.dtype==np.float64 and joints.shape==(2,5) and np.isfinite(joints).all(),'Joint history differs')
    frames=[{},{}]
    for name in CAMERAS:
        image=packet[name]
        require(image.dtype==np.uint8 and image.shape==(2,224,224,3),'RGB history differs')
        for i in range(2):frames[i][name]=image[i]
    for i in range(2):frames[i].update(zip(JOINTS,joints[i],strict=True))
    _,input_sha=serving.prepare_history(*frames,previous_step=control-1,current_step=control)
    require(input_sha==native['input_sha256'],'Archived adjacent RGB/joint input hash differs')
    # Exact original proposals.ObservationWindow byte algorithm, not a render.
    digest=hashlib.sha256()
    for i,t in enumerate((control-1,control)):
        digest.update(str(t).encode('ascii')+b':')
        for name in CAMERAS:digest.update(packet[name][i].tobytes(order='C'))
        digest.update(np.asarray(joints[i],dtype='<f8').tobytes())
    require(digest.hexdigest()==meta['observation_sha256'],'Archived observation window hash differs')
    for key in ('policy',):
        generator=np.random.default_rng();generator.bit_generator.state=native['query_rng'][key]
        require(identity(generator.bit_generator.state)==identity(native['query_rng'][key]),'Policy RNG state decode differs')
    generator=np.random.default_rng();generator.bit_generator.state=native['env_rng']
    require(identity(generator.bit_generator.state)==identity(native['env_rng']),'Environment RNG state decode differs')
    counts=native['counters']
    require(type(counts)is dict and all(type(v)is int and v>=0 for v in counts.values()),'Historical counters differ')
    return dict(cut_id=slot['cut_id'],root_id=slot['root_id'],head=slot['head'],control=control,source_id=slot['source_id'],
        status='ARCHIVED_PACKET_INPUT_QUEUE_RNG_PASS',native_sha256=cut['native_sha256'],
        native_blob_sha256=native['native_sha256'],native_blob_bytes=packet['native_blob_proof']['bytes'],
        integration_sha256=meta['integration_sha256'],
        input_sha256=input_sha,observation_sha256=meta['observation_sha256'],pending_lanes=len(pending),
        queue_sha256=cut['queue_sha256'],rng_sha256=cut['rng_sha256'],source_sha256=cut['source_sha256'],
        packet_bytes=len(body),native_restore_executed=False)


def check(path,entry,deadline,serving):
    require(entry['run_id']==RUN and entry['contract']==BINDING and entry['uploaded']['sha256']==ARCHIVE_SHA
            and entry['uploaded']['bytes']==225560270 and len(entry['files'])==171,'Accepted archive identity differs')
    bodies=read_archive(path,entry,deadline)
    labels=json.loads(bodies['PAIR_LABELS.json']);result=json.loads(bodies['AB_A_PAIR_RESULT.json'])
    require(labels==result['pair_labels'] and result['run_id']==RUN and result['binding']==BINDING,'Historical labels identity differs')
    rows=labels['rows'];slots=entry['expected_slots']
    require(len(rows)==32 and [r['slot'] for r in rows]==slots and [s['order'] for s in slots]==list(range(32)),
            'Original slot denominator/order differs')
    indexed={r['name']:r for r in entry['files']};expected={};outputs={};missing=[]
    for row in rows:
        slot=row['slot'];name='CUT_'+slot['cut_id']+'.npz'
        if row['cut_identity'] is None:
            require(name not in indexed and 'CUT_'+slot['cut_id']+'.json' not in indexed
                    and 'CAPTURE_ORIGINAL_NATIVE_FULL_SUCCESS' in row['missing_reasons']
                    and row['label'] is None and row['features'] is None,'Missing historical cut differs')
            missing.append(dict(slot=slot,status='HISTORICAL_PARENT_SUCCESS_CUT_UNAVAILABLE',missing_reasons=row['missing_reasons']))
        else:
            meta=json.loads(bodies['CUT_'+slot['cut_id']+'.json'])
            require(meta['cut_identity']==row['cut_identity'] and meta['features']==row['features'],'Original cut metadata differs')
            expected[name]=(slot,meta)
    require(len(expected)==30 and len(missing)==2,'Historical materialized/missing denominator differs')
    with tarfile.open(path,'r|gz') as archive:
        for member in archive:
            require(time.monotonic()<deadline,'CPU native packet audit deadline reached')
            if member.name not in expected:continue
            require(member.name not in outputs and member.isfile() and member.size==indexed[member.name]['bytes']<=16*1024**2,
                    'Native member byte bound differs')
            with archive.extractfile(member) as source:body=source.read(member.size+1)
            require(len(body)==member.size and sha(body)==indexed[member.name]['sha256'],'Native member digest differs')
            slot,meta=expected[member.name];outputs[member.name]=packet_check(body,meta,slot,serving,deadline)
    require(outputs.keys()==expected.keys(),'Native packet missing')
    ordered=[outputs['CUT_'+r['slot']['cut_id']+'.npz'] if r['cut_identity'] else next(m for m in missing if m['slot']==r['slot']) for r in rows]
    selected=[next(r for r in rows if r['slot']['head']==head and r['slot']['control']==7) for head in (6101,6102)]
    admission=dict(source_run_id=RUN,source_binding=BINDING,source_archive_sha256=ARCHIVE_SHA,codec_sha256=CODEC_SHA,
        engineering_only=True,source_mutation_allowed=False,selected_by='First frozen root and first cut per head; no outcome selection',cuts=[])
    for row in selected:
        slot=row['slot'];cut=slot['cut_id']
        admission['cuts'].append(dict(**{k:slot[k] for k in ('root_id','head','cut_id','control','source_id')},
            source_sha256=row['cut_identity']['source_sha256'],metadata=indexed['CUT_'+cut+'.json'],native=indexed['CUT_'+cut+'.npz']))
    report=dict(status='ARCHIVED_NATIVE_PACKETS_CPU_AUDITED',source_run_id=RUN,source_binding=BINDING,archive_sha256=ARCHIVE_SHA,
        planned_slots=32,materialized_cuts=30,parent_missing=2,rows=ordered,native_calls=0,model_loads=0,policy_queries=0,
        optimizer_updates=0,new_Y_labels=0,native_qualified=False,automatic_replay=False,
        limitations=['Archived bytes only; no fresh rendering, MuJoCo restore, policy inference or actual STOP/resume',
            'Original counters retained; no new scientific outcomes or independent roots'])
    return report,admission
