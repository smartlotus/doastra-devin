"""Offline acquisition070 preflight/closeout; no network or install capability."""
from pathlib import Path
import json,hashlib,shutil,time,datetime,zipfile
ROOT=Path(__file__).resolve().parents[3]
CODE=Path(__file__).parent
OUT=ROOT/'reports/b1_second_task_20261028/smol_acquisition070'
BASE=ROOT/'reports/b1_second_task_20261028'
start=time.monotonic()
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p): return json.loads(p.read_text(encoding='utf8'))
def write(n,v): (OUT/n).write_text(json.dumps(v,indent=2)+'\n',encoding='utf8')
def allfiles(): return sorted(p for b in (CODE,OUT) for p in b.rglob('*') if p.is_file())
def disk(): return sum((p.stat().st_size+4095)//4096*4096 for p in allfiles())
assert not (OUT/'BUDGET.json').exists(), 'CLOSED_PHASE_NO_RERUN'
b=read(BASE/'smol_acquisition056/BUDGET.json')
assert b['remaining_conservative_bytes']==348223009
s=read(BASE/'smol_dependency054/SELECTION.json')
v=read(BASE/'smol_cpu053/DOWNLOAD.json')['verified']+read(BASE/'smol_acquisition056/DOWNLOAD.json')['verified']
assert len(v)==9
inputs=[BASE/x for x in ['smol_import048/BUDGET.json','smol_import048/DIAGNOSIS.json','smol_import048/CANDIDATE_INSTALL.txt','smol_cpu051/BUDGET.json','smol_cpu053/BUDGET.json','smol_cpu053/DOWNLOAD.json','smol_dependency054/BUDGET.json','smol_dependency054/SELECTION.json','smol_acquisition055/BUDGET.json','smol_acquisition056/BUDGET.json','smol_acquisition056/DOWNLOAD.json']]
for r in v:
 p=ROOT/r['path']; assert p.stat().st_size==r['bytes'] and sha(p)==r['sha256']
 with zipfile.ZipFile(p) as z: assert sum(x.file_size for x in z.infolist())==r['zip_expanded_bytes']
 inputs.append(p)
oldnames={Path(x['path']).name for x in v}
rows=[{k:r[k] for k in ('name','filename','url','size','sha256','selected_version','metadata_evidence')} for r in s['rows'] if r['filename'] not in oldnames]
assert len(rows)==13
for r in rows:
 e=r['metadata_evidence'];p=ROOT/e['path'];assert p.stat().st_size==e['bytes'] and sha(p)==e['sha256']
 assert any(x['filename']==r['filename'] and x['size']==r['size'] and x['url']==r['url'] and x['digests']['sha256']==r['sha256'] and x.get('yanked') is False for x in read(p)['urls'])
 inputs.append(p)
lerobot=next(r for r in s['verified_wheels'] if Path(r['path']).name.startswith('lerobot-'))
p=ROOT/lerobot['path'];assert sha(p)==lerobot['sha256']; inputs.append(p)
expanded=sum(x['zip_expanded_bytes'] for x in v)+lerobot['expanded_bytes']
free=shutil.disk_usage('C:/').free
required=3221225472+36450000+expanded
payload=sum(r['size'] for r in rows)
first_projected=(rows[0]['size']+4095)//4096*4096+262144
f=dict(owner='/root/smol_acquisition070',observed_at=datetime.datetime.now().astimezone().isoformat(),original_limit_bytes=536870912,inherited_consumed_bytes=188647903,inherited_remaining_bytes=348223009,phase_cap_combined_bytes=83886080,phase_wall_limit_seconds=300,first_transfer_failure_stop=True,max_requests_per_missing_url=1,required_transport='TLS1.2 only + HTTP1.1; normal certificate verification; no retry; no credentials',missing=rows,reused_verified=v,missing_payload_bytes=payload,payload_plus_cluster_rounded_wheels_bytes=payload+sum((r['size']+4095)//4096*4096 for r in rows),free_bytes=free,disk_floor_bytes=3221225472,root_temporary_reserve_bytes=36450000,known_expansion_reserve_bytes=expanded,required_before_payload_bytes=required,first_request_required_free_bytes=required+first_projected,space_shortfall_before_payload_bytes=max(0,required-free),installation_temporary_upper_bound_bytes=None,new_network_evidence='Root reports B2 LLVM+ICU collected under same transport with valid SHA; does not establish these URLs are reachable')
write('FREEZE.json',f)
write('INPUT_SHA256.json',{'files':[dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(set(inputs))]})
assert free<required+first_projected,'Unexpected changed space; this closeout script must not download'
write('DOWNLOAD.json',dict(status='SPACE_STOP_BEFORE_HTTP',attempts=[],verified=[],http_requests=0,transfer_failures=0,network_charge_bytes=0,new_wheels=0,partial_files=0,old_wheels_revalidated=9,old_sha_and_zip_directory_pass=True,elapsed_seconds=time.monotonic()-start,phase_closed=True,installation_attempts=0,native_probe_attempts=0))
(OUT/'REPORT.md').write_text('''# Smol acquisition070 — stopped before HTTP

070 inherited the original 512 MiB contract: consumed 188647903 B, remaining 348223009 B. Root authorized only the 13 missing fixed wheels, combined new network plus disk <=80 MiB, <=300 s, one request per URL and stop on first transfer/TLS failure. The protocol would be process-local TLS1.2 + HTTP1.1 with certificate validation. No request was made because the space admission failed; no transport was tested.

Read project AGENTS, full doastra-research skill, science-first/runtime-capabilities/project-map references, pipeline-ops SKILL, Ops PROJECT/PROTOCOL and AGENT_WORKFLOW. Root retains Git/shared/provider ownership. Branch read-only: codex/n20-repair-20261012; unrelated dirty files preserved. No competing070 worker or preexisting070 paths were observed.

All 9 prior full wheels were revalidated by size/SHA and ZIP central-directory expansion; unchanged and reused by reference. All 13 selected URLs, versions, sizes and SHA values were verified against retained public PyPI metadata and non-yanked identity. INPUT_SHA256.json binds 048/051/053/054/055/056 evidence, metadata and old wheels. FREEZE.json contains the exact missing set and observed capacity. No dependencies added or upgraded.

'''+f'Observed free {free} B. Required floor 3221225472 + existing temporary reserve 36450000 + known nine-wheel/LeRobot expansion reserve {expanded} = {required} B before new payload. Shortfall {max(0,required-free)} B; first-request admission additionally needs {first_projected} B for rounded deepdiff and evidence headroom. Missing compressed bytes {payload}; network plus cluster-rounded retained wheels fits80 MiB before evidence, but space does not.\n\n'+'''0 HTTP requests, 0 transfer failures, 0 network bytes, 0 new wheels or partials. No runtime070 directory was needed. No installation, extraction, model/native/probe/provider/credential/environment changes, deletion, termination, or Git mutation. No claim of full environment readiness or student learning. All failure/old evidence retained.

The original failed-attempt rule (expected full size+1), success rule (exact payload size), and4096-byte per-file rounded disk accounting are retained. Only070 source/report files are charged now; BUDGET.json includes itself, fingerprints and whitelist. Cluster rounding is an estimate, not allocation measurement. Protocol overhead remains unmeasured under the inherited payload-accounting convention.

Installation cannot yet be priced completely:13 missing ZIP expansions and installer temporary bound remain unknown; known expansion floor is148335797 B. Acquisition closed without retry. Any next attempt requires fresh real free-space evidence sufficient for frozen reserves and expected payload; no resource expansion performed here. Root receives the exact backup whitelist (no runtime payloads). No cloud-backup claim.

Executed offline closeout with system Python, -I -B -X utf8, from explicit project workdir. This is space-stop evidence, not native acceptance. No network-capable code is included in070.
''',encoding='utf8')
write('BUDGET.json',{})
write('DELIVERY_SHA256.json',{})
write('BACKUP_WHITELIST.json',{})
for _ in range(4):
 write('BACKUP_WHITELIST.json',{'files':[p.relative_to(ROOT).as_posix() for p in allfiles()],'excluded':['all .runtime wheels/partials/environments','all prior unchanged inputs']})
 write('BUDGET.json',dict(original_limit_bytes=536870912,inherited_consumed_bytes=188647903,inherited_remaining_conservative_bytes=348223009,new_phase_cap_bytes=83886080,new_network_charged_upper_bytes=0,http_requests=0,transfer_failures=0,new_disk_logical_bytes=sum(p.stat().st_size for p in allfiles()),new_disk_cluster_rounded_estimate_bytes=disk(),new_combined_cost_bytes=disk(),remaining_conservative_bytes=348223009-disk(),phase_closed=True,installation_attempts=0,native_probe_attempts=0))
 write('DELIVERY_SHA256.json',{'files':[dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for p in allfiles() if p.name!='DELIVERY_SHA256.json']})
assert read(OUT/'BUDGET.json')['new_disk_cluster_rounded_estimate_bytes']==disk()
print(json.dumps({'status':'SPACE_STOP_BEFORE_HTTP','free':free,'required':required,'budget':read(OUT/'BUDGET.json')}))
