"""Source closure only; actual formal assets remain explicit external inputs."""
import argparse
from pathlib import Path
import subprocess
import sys
import tarfile
import json
from research.pusht_act_pool_20261021.portable_unit.manifest import sha,atomic


def build(root,output):
    root=Path(root).resolve();output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False)
    paths=list((root/'research/act_time_mix_20261021/formal_v1').glob('*.py'))
    paths+=[root/'research/act_time_mix_20261021'/x for x in ('core.py','driver.py')]
    paths+=list((root/'research/pusht_act_pool_20261021/portable_unit').glob('*.py'))
    paths+=[root/name for name in ('research/matched_labeler/packet.py',
        'research/pusht_pool_a160_20261021_v1/common.py','scripts/colab_cli_20261020/saved_timing_native.py',
        'research/pusht_observation_m2_20261021/gate.py')]
    paths+=[root/'research/pusht_dataset192_export_fix_20261023'/name for name in ('sharded.py','download.py')]
    paths+=[root/'plans/act_time_mix_20261021/FORMAL_V1.json']
    files={p.relative_to(root).as_posix():sha(p) for p in sorted(paths)}
    archive=output/'sources.tar'
    with tarfile.open(archive,'x') as t:
        for name in files:t.add(root/name,arcname=name,recursive=False)
    unpack=output/'relocated';unpack.mkdir()
    with tarfile.open(archive) as t:
        for member in t:
            if not member.isfile() or member.name not in files:raise ValueError('Unexpected source member')
            target=unpack/member.name;target.resolve().relative_to(unpack);target.parent.mkdir(parents=True,exist_ok=True)
            with t.extractfile(member) as src,target.open('xb') as dst:dst.write(src.read())
            if sha(target)!=files[member.name]:raise ValueError('Source relocation readback differs')
    code='''import sys,json
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from research.act_time_mix_20261021.formal_v1.inputs import ready,read
root=Path(sys.argv[1]);c=read(root/'plans/act_time_mix_20261021/FORMAL_V1.json')
try:ready(root,c)
except ValueError as e:
 assert str(e).startswith('UNBOUND:'),str(e)
 print(json.dumps(dict(status='RELOCATED_FORMAL_READER_REJECTS_UNBOUND',missing=str(e),model_loads=0,optimizer_updates=0)))
else:raise AssertionError('Missing actual formal assets must not run')
'''
    child=subprocess.run([sys.executable,'-I','-B','-c',code,str(unpack)],cwd=output,capture_output=True,text=True)
    atomic(output/'CHILD.json',dict(returncode=child.returncode,stdout=child.stdout,stderr=child.stderr))
    if child.returncode:raise RuntimeError('Actual relocated source reader failed; child evidence retained')
    result=dict(status='SOURCE_CLOSURE_RELOCATION_PASS_FORMAL_INPUTS_UNBOUND',source_archive_sha256=sha(archive),
                source_archive_bytes=archive.stat().st_size,files_sha256=files,reader=json.loads(child.stdout),
                package_scope='SOURCE_ONLY_NOT_A_DATASET_OR_MODEL',VM_calls=0)
    atomic(output/'RESULT.json',result);return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    print(json.dumps(build(a.root,a.output)))
