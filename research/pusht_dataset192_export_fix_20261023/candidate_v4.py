"""Fresh successor of closed run003; preserves every frozen V3 source file."""
from pathlib import Path
import argparse,copy,json
from host_v4 import ROOT,HERE,validate
from binding import read,write,sha

def candidate(parent,output,run,private,alias,initial,active):
    b=read(parent);old=Path(b['run_dir'])/'CONTROLLER_FINAL.json'
    if read(old).get('release',{}).get('status')!='RELEASE_CONFIRMED':raise ValueError('Exact predecessor release required')
    for p in (run,private,initial,active,output):Path(p).resolve().relative_to(ROOT)
    if Path(run).exists() or Path(private).exists() or alias==b['alias']:raise ValueError('Fresh successor identity required')
    b=copy.deepcopy(b)
    b.update(host_revision='DATA192_GZIP32K_GET_CONFIRM_V4',export_fix_revision='GET_BOUNDARY_V4_GZIP32K',
             run_dir=str(Path(run).resolve()),private_dir=str(Path(private).resolve()),alias=alias,
             initial_access_generation=str(Path(initial).resolve()),access_projection=str(Path(active).resolve()),
             access_path=str(Path(active).resolve()),host_entry_path=(HERE/'entry_v4.py').relative_to(ROOT).as_posix(),
             host_launch_path=(HERE/'launch_v4.py').relative_to(ROOT).as_posix())
    b['prior_closed_predecessors']=b.get('prior_closed_predecessors',[])+[b['host_predecessor']]
    b['host_predecessor']=dict(binding_sha256=sha(parent),final_path=old.relative_to(ROOT).as_posix(),final_sha256=sha(old),
        outcome='SOURCE_PACKET_PUT_BODY_WRITE_TIMEOUT_EXACT_RELEASED',costs_preserved=True)
    b['bootstrap']['bootstrap_packet.py']=(HERE/'bootstrap_packet.py').relative_to(ROOT).as_posix()
    for name in ('host_v4.py','entry_v4.py','launch_v4.py','adapter_v4.py','transport_put_v4.py',
                 'upload_confirmation_v4.py','bootstrap_packet.py','verify_saved_v4.py','candidate_v4.py'):
        p=HERE/name;b['source_sha256'][p.relative_to(ROOT).as_posix()]=sha(p)
    write(output,b);validate(output,require_access=False)
    return dict(path=str(output),sha256=sha(output),source_count=len(b['source_sha256']),VM=0)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('parent','output','run','private','alias','initial','active'):p.add_argument('--'+name,required=True)
    print(json.dumps(candidate(**vars(p.parse_args()))))
