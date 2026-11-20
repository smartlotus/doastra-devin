"""Finite CPU-only projection of fixed original expert archives; no raw archive saved."""
import hashlib
import importlib.util
import json
from pathlib import Path
import signal
import time

INDEX_SHA='899dc3afd6cc204875abe1cf4ac62670323fa053feb565f865e3f824bf9c73af'
EXTRACT_SHA='c5ce70010b307b692b748ffd73ae67bd66a22e9944d7ecbb903e3bbb0af15dbc'
TRANSPORT_SHA='442887732886fdaa2477aee965194407ab91d961fcb87fa8c7f4e73a9e360bb1'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):
    with Path(p).open('x',encoding='utf8') as f:json.dump(v,f,indent=2,allow_nan=False)
def load(path,name,expected):
    if sha(path)!=expected:raise ValueError('Exact source SHA required')
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def timeout(signum,frame):raise TimeoutError('Finite CPU read deadline')

def execute(config,source,output):
    """Single provider process: each root verified then committed; first error stops."""
    source=Path(source);output=Path(output)
    cfg=json.loads(Path(config).read_text());now=time.time()
    if (cfg['schema']!='act.expert96.cpu-read.v1' or cfg['worker_seconds']!=900
            or cfg['provider_seconds']!=1200 or cfg['gpu'] is not False
            or cfg['model_calls']!=0 or cfg['native_calls']!=0 or cfg['training_updates']!=0
            or cfg['automatic_replay'] is not False):raise ValueError('Frozen read-only scope differs')
    if now>cfg['dispatch_not_after_epoch']:raise TimeoutError('Dispatch window exhausted')
    if sha(source/'SOURCE_INDEX.json')!=INDEX_SHA:raise ValueError('Fixed96 index changed')
    candidates=[Path(p) for p in cfg['grant_paths'] if Path(p).is_file()]
    if len(candidates)!=1 or sha(candidates[0])!=cfg['grant_sha256']:raise ValueError('Exact one mounted existing grant required')
    grant=json.loads(candidates[0].read_text())
    if grant['expires_at_epoch']<now+cfg['worker_seconds']+120:raise TimeoutError('Original short grant cannot cover finite read')
    ex=load(source/'extract.py','act_exact96_extract',EXTRACT_SHA)
    tr=load(source/'drive_transport.py','act_pinned_read_transport',TRANSPORT_SHA)
    index=ex.load_index();records=index['episodes']
    if len(records)!=96 or sum(r['raw']['bytes'] for r in records)!=2495887360:raise ValueError('Exact96 byte scope differs')
    output.mkdir(parents=True,exist_ok=False)
    (output/'SOURCE_INDEX.json').write_bytes((source/'SOURCE_INDEX.json').read_bytes())
    ex.HERE=output
    auth=tr.ShortAuth(candidates[0]);api=tr.DriveAPI(auth)
    result=dict(schema='act.expert96.cpu-result.v1',status='READING',verified=[],failed_root=None,
                source_index_sha256=INDEX_SHA,new_model_calls=0,new_native_calls=0,new_training_updates=0,
                gpu=False,raw_archives_saved=0,automatic_replay=False,started_epoch=now)
    write(output/'INTENT.json',dict(config_sha256=sha(config),source_index_sha256=INDEX_SHA,
         roots=[r['root'] for r in records],original_tar_bytes=2495887360,worker_seconds=900,provider_seconds=1200))
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,900)
    try:
        for row in records:
            result['failed_root']=row['root']
            if (output.parent/'STOP').exists():raise InterruptedError('Read STOP requested')
            # Each root remains an exact original object. Never follow a redirect,
            # retry a request, save a raw tar, or construct a model/native worker.
            r=api.request('GET',tr.API+'files/'+tr.identifier(row['raw']['file_id']),
                params={'alt':'media'},headers={'Cache-Control':'no-cache','Accept-Encoding':'identity'},stream=True)
            try:
                r.raw.decode_content=False
                projection=ex.extract_stream(r.raw,row)
            finally:r.close()
            committed=ex.commit(projection)
            result['verified'].append(dict(root=row['root'],bytes=committed['bytes'],sha256=committed['sha256'],states=len(projection['states']),actions=row['steps'],original_tar_sha256=row['raw']['sha256']))
            print(json.dumps(dict(event='EXPERT_ROOT_VERIFIED',root=row['root'],verified=len(result['verified']),total=96)),flush=True)
        result.update(status='ALL96_ORIGINAL_BYTES_VERIFIED',failed_root=None)
    except BaseException as e:
        result.update(status='PARTIAL_OR_FAILED_NO_AUTOMATIC_REPLAY',error_type=type(e).__name__)
        if isinstance(e,FileNotFoundError):result['missing_local_filename']=Path(e.filename).name if e.filename else None
    finally:
        signal.setitimer(signal.ITIMER_REAL,0);api.session.close()
        result.update(finished_epoch=time.time(),verified_count=len(result['verified']))
        write(output/'RESULT.json',result)
    print(json.dumps(dict(event='EXPERT_READ_TERMINAL',status=result['status'],verified=result['verified_count'],gpu=False)),flush=True)
    return result

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--source',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    v=execute(a.config,a.source,a.output)
    raise SystemExit(0 if v['status']=='ALL96_ORIGINAL_BYTES_VERIFIED' else 2)
