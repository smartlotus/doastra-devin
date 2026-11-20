"""Actual Kaggle/assigned-Linux entry; original exact-runtime child, new task argv."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import signal
import subprocess
import sys
import tarfile
import time
import uuid
from contextlib import contextmanager


@contextmanager
def stop_on_signal(stop):
    """A direct supervisor TERM/INT requests original bounded STOP, not orphaning."""
    previous={}
    def handler(signum, frame):
        Path(stop).touch(exist_ok=True)
    try:
        for sig in (signal.SIGTERM,signal.SIGINT):
            previous[sig]=signal.signal(sig,handler)
        yield
    finally:
        for sig,fn in previous.items():signal.signal(sig,fn)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024**2),b''):h.update(block)
    return h.hexdigest()


def save(path,value):
    with Path(path).open('x',encoding='utf8') as stream:json.dump(value,stream,sort_keys=True)


def unpack(packet,target,expected):
    if sha(packet)!=expected:raise ValueError('Actual deployment packet SHA differs')
    target.mkdir(parents=True,exist_ok=False)
    with tarfile.open(packet) as archive:
        seen=set()
        for member in archive:
            name=PurePosixPath(member.name)
            if not member.isfile() or name.is_absolute() or '..' in name.parts or member.name in seen:
                raise ValueError('Exact regular unique relative deployment members')
            seen.add(member.name);p=target.joinpath(*name.parts);p.parent.mkdir(parents=True,exist_ok=True)
            with archive.extractfile(member) as source,p.open('xb') as destination:shutil.copyfileobj(source,destination)


def runtime_child(payload_path):
    payload=json.loads(Path(payload_path).read_bytes());root=Path(payload['config']['cold'])
    sys.path.insert(0,str(root))
    from research.act_continuation_20261027.recovery351.deployment003.binding import policy,asset
    plan=policy(root);source=asset(root,plan['original_exact_bootstrap'])
    ns={'__name__':'recovery351_original_exact_runtime'}
    exec(compile(source.read_bytes(),str(source),'exec'),ns)
    tree=ast.parse(source.read_bytes());fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='child')
    strings=[n for n in ast.walk(fn) if isinstance(n,ast.Constant) and
             n.value=='research.act_eval_suffix_kaggle_20261026.prospective_mainline001.runtime']
    if len(strings)!=1:raise ValueError('One original exact-runtime relay exec required')
    strings[0].value='research.act_continuation_20261027.recovery351.deployment003.relay'
    mounts={payload['runtime_ref']:payload['runtime_mount'],payload['training_ref']:payload['training_mount'],
            payload['grant_ref']:str(Path(payload['home'])/'grant_input'),payload['input_ref']:str(root)}
    ns['mount']=lambda ref:Path(mounts[ref])
    exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),str(source)+'::recovery351-relay','exec'),ns)
    return ns['child'](payload)


def entry(args):
    started_wall=time.time();started=time.monotonic();os.umask(0o077)
    assignment=json.loads(Path(args.assignment).read_bytes())
    job_uuid=assignment['notebook_uuid'];uuid.UUID(job_uuid)
    home=Path(args.home).resolve();home.mkdir(parents=True,exist_ok=False)
    root=home/'cold';unpack(Path(args.packet),root,args.packet_sha256)
    sys.path.insert(0,str(root))
    from research.act_continuation_20261027.recovery351.deployment003.binding import assignment as verify,policy
    context=verify(assignment,args.packet_sha256);plan=policy(root)
    save(root/'ASSIGNMENT.json',assignment);save(root/'JOB_CONFIG.json',context)
    save(root/'PACKET_ORIGIN.json',dict(sha256=args.packet_sha256,bytes=Path(args.packet).stat().st_size))
    save(root/'DEPLOYMENT_STARTED.json',dict(started_wall=started_wall,provider_seconds=37810))
    save(root/'DEPLOYMENT_RUNTIME.json',dict(training_mount=str(Path(args.training_mount).resolve())))
    config=dict(schema='act-recovery351-relay003',context=context,cold=str(root),worker_base=str(root),
        config_sha256=sha(root/'CONFIG.json'),source_packet_sha256=args.packet_sha256,
        wall_seconds=37800,provider_cap_seconds=37810,eligible_episodes=351,preserved_measured=31,
        preserved_unknown=2,qualification_queries=4,prior_qualification_queries=12,retry=False)
    payload=dict(plan['exact_runtime_payload'],config=config,home=str(home),runtime_mount=str(Path(args.runtime_mount).resolve()),
        training_mount=str(Path(args.training_mount).resolve()),grant_ref='runtime-explicit-grant',
        grant=dict(sha256=sha(args.grant),bytes=Path(args.grant).stat().st_size))
    (home/'grant_input').mkdir();shutil.copyfile(args.grant,home/'grant_input/access.json')
    save(home/'PAYLOAD.private.json',payload)
    # This public context is the exact host relay attachment, not a credential.
    output=Path(args.output).resolve();output.mkdir(parents=True,exist_ok=False)
    save(output/'ACTUAL_CONTEXT.json',dict(context=context,worker_config=config,home=str(home),
        boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),started_wall=started_wall))
    from research.act_eval_suffix_kaggle_20261026.prospective_mainline001.owned import supervise
    remaining=37800-(time.monotonic()-started)
    try:
        with stop_on_signal(root/'STOP'), (home/'RUNTIME.private.log').open('xb') as log:
            supervise([sys.executable,'-B',str(Path(__file__).resolve()),'--child',str(home/'PAYLOAD.private.json')],
                root/'STOP',remaining,grace=180,stdout=log,stderr=subprocess.STDOUT,cwd=root)
    finally:
        # Provider terminal originals stay in cold. Only explicit safe metadata is copied to notebook output.
        for name in ('LATE_BINDING.json','RECOVERY351_SETUP.json','recovery351_terminal/SUPERVISOR_TERMINAL.json',
                     'recovery351_terminal/PROVIDER.json','recovery351_terminal/LOCAL_ARCHIVE.json'):
            p=root/name
            if p.is_file():shutil.copyfile(p,output/name.replace('/','__'))
        save(output/'ENTRY_EXIT.json',dict(provider_release_confirmed=False,observed_wall=time.time(),
            original_assignment=context,automatic_replacement=False))


def main():
    if len(sys.argv)>1 and sys.argv[1]=='--child':return runtime_child(sys.argv[2])
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('packet','packet-sha256','assignment','grant','runtime-mount','training-mount','home','output'):
        p.add_argument('--'+name,required=True)
    return entry(p.parse_args())


if __name__=='__main__':main()
