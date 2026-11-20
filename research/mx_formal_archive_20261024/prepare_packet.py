"""Freeze complete assembled MX inputs, not the historical source-only list."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tarfile
from research.pusht_act_pool_20261021.portable_unit.manifest import read,sha,atomic

ROOT=Path(__file__).resolve().parents[2]
EXCLUDED={'ASSEMBLED.json','METADATA_READER.json'}

def inventory(stage):
    stage=Path(stage).resolve()
    for name in ('MX_CONTRACT.json','INPUT_DOWNLOADS.json','ASSEMBLED.json'):
        if not (stage/name).is_file():raise ValueError('Complete actual input assembly required')
    assembled=read(stage/'ASSEMBLED.json')
    if (assembled.get('status')!='ACTUAL_MX_INPUT_METADATA_BOUND_CLOUD_RESTORE_PENDING'
            or assembled['contract_sha256']!=sha(stage/'MX_CONTRACT.json')):
        raise ValueError('Assembled scientific contract changed')
    files={}
    for p in sorted(stage.rglob('*')):
        if p.is_symlink():raise ValueError('Source symlink refused')
        if not p.is_file():continue
        name=p.relative_to(stage).as_posix()
        if name in EXCLUDED:continue
        if any(x in ('private','.private','__pycache__','work','run') for x in p.relative_to(stage).parts):
            raise ValueError('Private/runtime files cannot enter deployment')
        if p.suffix in ('.pyc','.pending','.pt','.pth'):raise ValueError('Unplanned binary/runtime object')
        files[name]=dict(bytes=p.stat().st_size,sha256=sha(p))
    return files

def prepare(stage,output):
    stage=Path(stage).resolve();stage.relative_to(ROOT)
    output=Path(output).resolve();output.relative_to(ROOT)
    if stage==output or stage in output.parents or output in stage.parents:
        raise ValueError('Separate non-nested source and output directories required')
    files=inventory(stage);output.mkdir(parents=True,exist_ok=False)
    archive=output/'SOURCE_PACKET.tar'
    with tarfile.open(archive,'x',format=tarfile.PAX_FORMAT) as tf:
        for name,ref in files.items():
            p=stage/name
            if p.stat().st_size!=ref['bytes'] or sha(p)!=ref['sha256']:raise ValueError('Input changed during seal')
            info=tf.gettarinfo(str(p),arcname=name)
            info.uid=info.gid=0;info.uname=info.gname='';info.mtime=0;info.mode=0o644
            with p.open('rb') as f:tf.addfile(info,f)
    cold=output/'cold';cold.mkdir()
    with tarfile.open(archive) as tf:
        members=tf.getmembers()
        if len(members)!=len(files) or {m.name for m in members}!=set(files):raise ValueError('Archive inventory differs')
        for m in members:
            if not m.isfile() or m.size!=files[m.name]['bytes']:raise ValueError('Archive member differs')
            dest=cold/m.name;dest.resolve().relative_to(cold);dest.parent.mkdir(parents=True,exist_ok=True)
            with tf.extractfile(m) as src,dest.open('xb') as out:out.write(src.read())
            if sha(dest)!=files[m.name]['sha256']:raise ValueError('Archive member SHA differs')
    code='''import sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from research.act_time_mix_20261021.formal_v1 import cloud_inputs,inputs,train,job,prefix,native
p=Path(sys.argv[1]);c=inputs.read(p/'MX_CONTRACT.json')
assert train.ready is inputs.ready
cloud_inputs.metadata_ready(p,c,inputs.read(p/'INPUT_DOWNLOADS.json'))
assert c['total_updates']==500 and c['expected_episodes']==24
print('COLD_COMPLETE_INPUT_PACKET_METADATA_PASS')
'''
    child=subprocess.run([sys.executable,'-I','-B','-c',code,str(cold)],cwd=output,capture_output=True,text=True)
    atomic(output/'COLD_CHECK.json',dict(returncode=child.returncode,stdout=child.stdout,stderr=child.stderr))
    if child.returncode:raise RuntimeError('Cold full deployment metadata reader failed')
    result=dict(status='COMPLETE_INPUT_PACKET_FROZEN_HOST_ADMISSION_REQUIRED',contract_path='MX_CONTRACT.json',
        contract_sha256=files['MX_CONTRACT.json']['sha256'],source_packet_sha256=sha(archive),
        source_packet_bytes=archive.stat().st_size,files=files,
        source_sha256={k:v['sha256'] for k,v in files.items() if k.endswith('.py')},
        actual_model_loads=0,actual_updates=0,actual_episodes=0,cloud_calls=0,
        pending='Host ownership/proxy/environment integration and admission; full cloud restore and same-VM prefix')
    atomic(output/'PREPARED.json',result)
    return {k:v for k,v in result.items() if k not in ('files','source_sha256')}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    print(json.dumps(prepare(a.stage,a.output)))
