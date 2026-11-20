"""Exact small metadata import for a clean pause on a released original VM.

The new VM uses the original /content directory, preserving absolute paths in
immutable receipts. Only runs and delivered metadata are imported; no STOP,
owner lock, process identity, access credential or outer final is replayed.
"""
import base64
import hashlib
import json
from pathlib import Path, PurePosixPath

MODELS=('24_7101','96_7101','24_7102','96_7102')
MAX_BYTES=16*1024**2


def digest(raw): return hashlib.sha256(raw).hexdigest()


def chunks(source,target):
    target=Path(target);target.mkdir(exist_ok=False);raw=Path(source).read_bytes()
    if len(raw)>MAX_BYTES*2: raise ValueError('Resume metadata exceeds bound')
    parts=[]
    for index,offset in enumerate(range(0,len(raw),32768)):
        name='resume_'+str(index).zfill(4)+'.bin';block=raw[offset:offset+32768]
        (target/name).write_bytes(block);parts.append(dict(name=name,bytes=len(block),sha256=digest(block)))
    value=dict(bytes=len(raw),sha256=digest(raw),parts=parts)
    (target/'RESUME_PARTS.json').write_text(json.dumps(value),encoding='utf8');return value


def assemble(base,expected):
    base=Path(base);spec=json.loads((base/'RESUME_PARTS.json').read_bytes());raw=bytearray()
    if spec['sha256']!=expected or not 0<spec['bytes']<=MAX_BYTES*2 or not 0<len(spec['parts'])<=1024:
        raise ValueError('Resume transport scope differs')
    for i,part in enumerate(spec['parts']):
        if part['name']!='resume_'+str(i).zfill(4)+'.bin' or not 0<part['bytes']<=32768:
            raise ValueError('Resume part order differs')
        block=(base/part['name']).read_bytes()
        if len(block)!=part['bytes'] or digest(block)!=part['sha256']: raise ValueError('Resume part bytes differ')
        raw.extend(block)
    if len(raw)!=spec['bytes'] or digest(raw)!=expected: raise ValueError('Full resume bytes differ')
    with (base/'RESUME_BUNDLE.json').open('xb') as stream: stream.write(raw)


def inspect(payload):
    if payload.get('schema')!='formal-act.clean-resume.v1': raise ValueError('Unknown resume format')
    original=payload['original_context']; base=payload['original_base']
    if base!='/content/formal_act_'+payload['origin_notebook_uuid'].replace('-',''):
        raise ValueError('Original absolute run base differs')
    final=payload['original_final'];release=payload['original_release']
    if (any(final.get(k)!=v for k,v in original.items())
            or final.get('status')!='PAUSED_SAFE_BOUNDARY' or final.get('all_training_children_closed') is not True
            or final.get('release_eligible') is not True or final.get('uncommitted_compute_unknown') is not False
            or final.get('persistence_unknown_status_paths')!=[]
            or release.get('status')!='RELEASE_CONFIRMED' or release.get('endpoint')!=original['endpoint']):
        raise ValueError('Original clean pause and release must be proven')
    files={};total=0
    # Use the original return allowlist, also available in the cloud bootstrap.
    try: from small_bundle import allowed
    except ModuleNotFoundError: from .small_bundle import allowed
    for name,row in payload['files'].items():
        if not allowed(name) or not name.startswith(('runs/','outputs/')):
            raise ValueError('Resume cannot import control or private files')
        raw=base64.b64decode(row['data'],validate=True);total+=len(raw)
        if len(raw)!=row['bytes'] or digest(raw)!=row['sha256'] or len(raw)>1024**2 or total>MAX_BYTES:
            raise ValueError('Original metadata bytes differ')
        files[name]=raw
    def read(name): return json.loads(files[name])
    q=read('runs/qualification/QUALIFICATION.json')
    if q.get('status')!='PASS' or q.get('actual_optimizer_updates')!=3 or q.get('formal_optimizer_updates')!=0:
        raise ValueError('Only completed original qualification can continue')
    def checkpoint(absolute,model,step):
        path=PurePosixPath(absolute); parent=PurePosixPath(base)/'runs'/model/'checkpoints'
        if path.parent!=parent: raise ValueError('Checkpoint outside original exact run')
        name=str(path.relative_to(PurePosixPath(base)))
        local=read(name); provider=read('runs/'+model+'/provider/'+path.stem+'.PROVIDER.json')
        run=read('runs/'+model+'/RUN.json')
        if (local.get('status')!='COMMITTED' or local.get('step')!=step or local.get('identity')!=run['identity']
                or provider.get('local_receipt_sha256')!=digest(files[name])
                or provider.get('status')!='PROVIDER_COMMITTED_READBACK_PASS'
                or provider.get('checkpoint_sha256')!=local['sha256'] or provider.get('checkpoint_bytes')!=local['bytes']
                or provider.get('identity')!=local['identity'] or provider.get('step')!=step):
            raise ValueError('Exact checkpoint/provider binding differs')
        return absolute
    for key,step in (('zero_receipt',0),('reference_receipt',2),('replay_receipt',2)):
        checkpoint(q[key],'qualification',step)
    decisions=[];remaining=False;paused=False;steps=0
    for model in MODELS:
        prefix='runs/'+model+'/'
        if prefix+'RUN.json' not in files:
            if any(n.startswith(prefix) for n in files): raise ValueError('Partial unbound run evidence')
            remaining=True;decisions.append(dict(model=model,mode='train',step=0));continue
        if remaining: raise ValueError('Registered model order was violated')
        status=read(prefix+'STATUS.json'); step=status.get('step');event=status.get('event')
        if type(step) is not int or not 0<=step<=5000: raise ValueError('Original update count invalid')
        if event=='COMPLETE_FIXED_FINAL' and step==5000:
            terminal=read(prefix+'TERMINAL.json');checkpoint(terminal['checkpoint'],model,5000)
            output='outputs/deliverables/pusht_formal_act_20261022/'+model+'/'
            for name in ('MODEL_MANIFEST','CHECKPOINT_PROVIDER_REF','FINAL_COMMITTED','RUN','TERMINAL'):
                read(output+name+'.json')
            decisions.append(dict(model=model,mode='already_complete',step=5000))
        elif event=='PAUSED' and step<5000 and not paused and prefix+'TERMINAL.json' not in files:
            receipt=checkpoint(status['receipt'],model,step)
            decisions.append(dict(model=model,mode='resume',step=step,checkpoint=receipt))
            remaining=True;paused=True
        else: raise ValueError('Only clean paused or completed runs can be imported')
        steps+=step
    if final.get('proven_formal_updates')!=steps or final.get('proven_engineering_updates')!=3:
        raise ValueError('Original aggregate call accounting differs')
    return files,decisions


def install(path,base,config):
    raw=Path(path).read_bytes()
    if len(raw)>MAX_BYTES*2 or digest(raw)!=config['resume_bundle_sha256']: raise ValueError('Bound resume bundle differs')
    payload=json.loads(raw);files,decisions=inspect(payload)
    if (str(Path(base))!=payload['original_base'] or config['endpoint']==payload['original_context']['endpoint']
            or config['source_packet_sha256']!=payload['original_context']['source_packet_sha256']):
        raise ValueError('Fresh allocation and identical frozen source required')
    for name in files:
        if (Path(base)/name).exists(): raise FileExistsError('Original metadata import cannot overwrite')
    for name,raw in files.items():
        target=Path(base)/name;target.parent.mkdir(parents=True,exist_ok=True)
        with target.open('xb') as stream: stream.write(raw)
    return decisions


def build(binding,ticket,evidence,release_path,output):
    from . import host
    from .portable_unit.manifest import atomic,read,sha
    b,_,_=host.validate(binding,ticket,require_access=False)
    run=Path(b['run_dir']);evidence=Path(evidence).resolve();evidence.relative_to(run.resolve())
    release_path=Path(release_path).resolve();release_path.relative_to(run.resolve())
    if not host.safe_release(run,b,evidence=evidence): raise ValueError('Original release barrier not proven')
    remote=read(run/'REMOTE_BINDING.json');release=read(release_path)
    release=release.get('release',release)
    inventory=read(evidence/'RETURN_BUNDLE_READBACK.json')['files'];files={}
    for name,spec in inventory.items():
        if not name.startswith(('runs/','outputs/')): continue
        raw=(evidence/'RETURNED'/name).read_bytes()
        if len(raw)!=spec['bytes'] or digest(raw)!=spec['sha256']: raise ValueError('Returned original metadata changed')
        files[name]=dict(spec,data=base64.b64encode(raw).decode())
    payload=dict(schema='formal-act.clean-resume.v1',original_base=remote['base'],
        origin_notebook_uuid=b['job_config'].get('origin_notebook_uuid',remote['notebook_uuid']),
        original_context={k:remote[k] for k in ('task_id','endpoint','notebook_uuid','source_packet_sha256')},
        original_final=read(evidence/'RETURNED/FINAL.json'),original_release=release,files=files)
    _,decisions=inspect(payload)
    output=Path(output).resolve();output.relative_to(host.ROOT);atomic(output,payload)
    return dict(path=str(output),sha256=sha(output),decisions=decisions,VM_calls=0)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    for name in ('binding','ticket','evidence','release-path','output'): p.add_argument('--'+name,required=True)
    a=p.parse_args();print(json.dumps(build(a.binding,a.ticket,a.evidence,a.release_path,a.output),indent=2))
