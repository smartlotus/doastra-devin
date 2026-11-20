"""Account exact048 file bytes and produce a scoped backup manifest."""
from pathlib import Path
import hashlib,json,shutil
ROOT=Path(__file__).resolve().parents[3]
SRC=Path(__file__).resolve().parent
OUT=ROOT/'reports/b1_second_task_20261028/smol_import048'
def write(name,obj): (OUT/name).write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n',encoding='utf8')
def files(): return sorted([p for d in (SRC,OUT) for p in d.rglob('*') if p.is_file()])
for _ in range(10):
    fs=files(); total=sum(p.stat().st_size for p in fs); clusters=sum((p.stat().st_size+4095)//4096*4096 for p in fs)
    write('BUDGET.json',dict(actual_new_logical_bytes=total,cluster_rounded_estimate_bytes=clusters,network_bytes=0,install_bytes=0,original_remaining_bytes=491973111,adjusted_remaining_logical_bytes=491973111-total,adjusted_remaining_conservative_bytes=491973111-clusters,task_file_limit=10*1024**2,free_bytes=shutil.disk_usage(ROOT).free,disk_floor_bytes=3*1024**3,logical_under_10MiB=total<=10*1024**2,note='048 analysis disk counted against original remaining; no budget reset. Cluster estimate is not physical-allocation measurement. Concurrent free-space delta not attributed to048.'))
    write('DELIVERY_SHA256.json',dict(files=[dict(path=str(p.relative_to(ROOT)).replace('\\','/'),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files() if p.name!='DELIVERY_SHA256.json']))
    fs=files()
    if total==sum(p.stat().st_size for p in fs) and clusters==sum((p.stat().st_size+4095)//4096*4096 for p in fs): break
else: raise AssertionError('Accounting did not stabilize')
assert total<=10*1024**2 and shutil.disk_usage(ROOT).free>=3*1024**3
print(json.dumps(json.loads((OUT/'BUDGET.json').read_text()),indent=2))
