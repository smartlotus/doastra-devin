"""Account scoped files and exact backup hashes; no imports of target packages."""
from pathlib import Path
import hashlib,json,shutil,sys
R=Path(__file__).resolve().parents[3]
S=R/'research/b1_second_task_20261028/smol_dependency054'
O=R/'reports/b1_second_task_20261028/smol_dependency054'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,indent=2)+'\n',encoding='utf8')
assert sys.flags.isolated and sys.dont_write_bytecode
sel=json.loads((O/'SELECTION.json').read_text())
assert len(sel['rows'])==17 and not sel['excluded_17'] and not sel['closure_conflicts']
assert sum(x['size'] for x in sel['rows'])==38523831
assert all(not x['exclude'] for x in sel['rows'])
for x in sel['verified_wheels']:
 p=R/x['path'];assert p.stat().st_size==x['bytes'] and sha(p)==x['sha256']
for x in json.loads((O/'INPUT_SHA256.json').read_text())['inputs']:
 p=R/x['path'];assert p.stat().st_size==x['bytes'] and sha(p)==x['sha256']
free=shutil.disk_usage(R).free;assert free>3*1024**3+36450000
for _ in range(8):
 files=sorted([p for folder in (S,O) for p in folder.iterdir() if p.is_file()])
 manifest=dict(files=[dict(path=p.relative_to(R).as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for p in files if p.name!='DELIVERY_SHA256.json'],include_manifest_itself=True)
 dump(O/'DELIVERY_SHA256.json',manifest)
 files=sorted([p for folder in (S,O) for p in folder.iterdir() if p.is_file()])
 logical=sum(p.stat().st_size for p in files);rounded=sum((p.stat().st_size+4095)//4096*4096 for p in files)
 dump(O/'BUDGET.json',dict(original_limit_bytes=536870912,inherited_remaining_bytes=350274925,inherited_charge_bytes=186595987,new_network_bytes=0,new_disk_logical_bytes=logical,new_disk_cluster_rounded_estimate_bytes=rounded,remaining_conservative_bytes=350274925-rounded,remaining_logical_bytes=350274925-logical,disk_floor_bytes=3221225472,root_reserve_bytes=36450000,observed_free_bytes=free,installation_attempts=0,native_probe_attempts=0,total_upper_bound_bytes=None))
files=sorted([p for folder in (S,O) for p in folder.iterdir() if p.is_file()])
b=json.loads((O/'BUDGET.json').read_text());assert b['new_disk_logical_bytes']==sum(p.stat().st_size for p in files)
manifest=json.loads((O/'DELIVERY_SHA256.json').read_text())
assert all(sha(R/x['path'])==x['sha256'] for x in manifest['files'])
print(json.dumps(dict(files=len(files),new_logical_bytes=b['new_disk_logical_bytes'],new_rounded_bytes=b['new_disk_cluster_rounded_estimate_bytes'],remaining=b['remaining_conservative_bytes'],verified_backup_hashes=len(manifest['files']),free_bytes=free)))
