"""Prepare a reviewable successor binding; no credentials or cloud calls."""
from pathlib import Path
import argparse
import copy
import json
from host import ROOT,HERE,validate
from binding import read,write,sha

def candidate(parent,output,run,private,alias,initial,active):
    b=read(parent);old=Path(b['run_dir'])/'CONTROLLER_FINAL.json'
    if read(old).get('release',{}).get('status')!='RELEASE_CONFIRMED':raise ValueError('Exact predecessor release required')
    for p in (run,private,initial,active,output):Path(p).resolve().relative_to(ROOT)
    if Path(run).exists() or Path(private).exists() or alias==b['alias']:raise ValueError('Fresh successor identity required')
    if Path(initial).resolve()==Path(active).resolve():raise ValueError('Separate active projection required')
    b=copy.deepcopy(b)
    b.update(export_fix_revision='GET_BOUNDARY_V3_SHARDS',run_dir=str(Path(run).resolve()),private_dir=str(Path(private).resolve()),
             alias=alias,initial_access_generation=str(Path(initial).resolve()),access_projection=str(Path(active).resolve()),
             access_path=str(Path(active).resolve()),host_entry_path=(HERE/'entry.py').relative_to(ROOT).as_posix(),
             host_launch_path=(HERE/'launch.py').relative_to(ROOT).as_posix(),
             export_fix_predecessor=dict(binding_sha256=sha(parent),final_path=old.relative_to(ROOT).as_posix(),final_sha256=sha(old)))
    for name in ('cloud_job.py','download.py','boundary.py','failure.py','sharded.py'):
        b['bootstrap'][name]=(HERE/name).relative_to(ROOT).as_posix()
    sources=list(HERE.glob('*.py'))
    sources += [ROOT/'scripts/colab_maintenance_20261021/storage'/n for n in ('mainline_access_v4.py','windows_tls_route_v1.py')]
    for p in sources:b['source_sha256'][p.relative_to(ROOT).as_posix()]=sha(p)
    write(output,b);validate(output,require_access=False)
    return dict(path=str(output),sha256=sha(output),source_count=len(b['source_sha256']),VM=0)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('parent','output','run','private','alias','initial','active'):p.add_argument('--'+name,required=True)
    print(json.dumps(candidate(**vars(p.parse_args()))))
