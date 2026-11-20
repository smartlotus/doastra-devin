from pathlib import Path
import json,hashlib,shutil,time,subprocess,zipfile,datetime
ROOT=Path(__file__).resolve().parents[4];CODE=Path(__file__).parent
PARENT=ROOT/'reports/b1_second_task_20261028/smol_acquisition070';OUT=PARENT/'resume001';RUN=ROOT/'.runtime/smol_acquisition070/resume001'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf8'))
def write(n,v):(OUT/n).write_text(json.dumps(v,indent=2)+'\n',encoding='utf8')
def files():return sorted(p for b in (CODE,OUT,RUN) for p in b.rglob('*') if p.is_file())
def disk():return sum((p.stat().st_size+4095)//4096*4096 for p in files())
assert not (OUT/'DOWNLOAD.json').exists() and not list(RUN.iterdir()),'NO_RERUN'
began=time.monotonic();freeze=read(PARENT/'FREEZE.json');rows=freeze['missing'];old=freeze['reused_verified']
assert len(rows)==13 and len(old)==9
assert read(PARENT/'BUDGET.json')['remaining_conservative_bytes']==348165665
inputs=[PARENT/'FREEZE.json',PARENT/'BUDGET.json',PARENT/'INPUT_SHA256.json',PARENT/'DOWNLOAD.json']
for v in old:
 p=ROOT/v['path'];assert p.stat().st_size==v['bytes'] and sha(p)==v['sha256'];inputs.append(p)
for r in rows:
 p=ROOT/r['metadata_evidence']['path'];e=r['metadata_evidence'];assert p.stat().st_size==e['bytes'] and sha(p)==e['sha256'];assert any(x['filename']==r['filename'] and x['size']==r['size'] and x['url']==r['url'] and x['digests']['sha256']==r['sha256'] and x.get('yanked') is False for x in read(p)['urls']);inputs.append(p)
write('INPUT_SHA256.json',{'files':[dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(set(inputs))]})
write('FREEZE.json',dict(owner='/root/smol_acquisition070',resume='resume001',observed_at=datetime.datetime.now().astimezone().isoformat(),original_limit_bytes=536870912,inherited_remaining_bytes=348165665,prior070_charge_bytes=57344,remaining_phase_cap_bytes=83828736,wall_limit_seconds=300,floor_bytes=3221225472,known_expansion_reserve_bytes=148335797,temporary_reserve_bytes=36450000,initial_free_bytes=shutil.disk_usage('C:/').free,rows=rows,reused_verified=old,first_transfer_failure_stop=True,one_request_per_url=True,transport='curl TLS1.2 min/max and HTTP1.1, normal certificate validation, no retries or credentials',unknown_future_expansion='Added to reserve upon ZIP inspection; no extraction'))
result=dict(status='PREFLIGHT',attempts=[],verified=[],network_charge_bytes=0,reported_payload_bytes=0,transfer_failures=0,old_verified_count=9)
write('DOWNLOAD.json',result)
try:
 for r in rows:
  free=shutil.disk_usage('C:/').free;known=148335797+sum(v['zip_expanded_bytes'] for v in result['verified']);projected=(r['size']+4095)//4096*4096+262144
  required=3221225472+36450000+known+projected
  result['last_space_check']=dict(name=r['name'],free_bytes=free,required_bytes=required,known_expansion_reserve_bytes=known,projected_payload_and_evidence_bytes=projected)
  assert free>=required,'SPACE_STOP'
  assert result['network_charge_bytes']+disk()+r['size']+1+projected<=83828736,'PHASE_CAP'
  assert result['network_charge_bytes']+disk()+r['size']+1+projected<=348165665,'ORIGINAL_CAP'
  timeout=min(45,300-(time.monotonic()-began)-5);assert timeout>0,'PHASE_DEADLINE'
  part=RUN/(r['filename']+'.partial');header=OUT/(r['name']+'.headers.bin')
  cmd=['curl.exe','--silent','--show-error','--fail','--proto','=https','--tlsv1.2','--tls-max','1.2','--http1.1','--retry','0','--connect-timeout','8','--max-time',str(timeout),'--max-filesize',str(r['size']),'--dump-header',str(header),'--output',str(part),'--write-out','%{http_code} %{size_download}',r['url']]
  t=time.monotonic()
  try:cp=subprocess.run(cmd,capture_output=True,timeout=timeout+0.5)
  except subprocess.TimeoutExpired as e:cp=subprocess.CompletedProcess(cmd,124,e.stdout or b'',e.stderr or b'')
  for k,v in [('stdout',cp.stdout),('stderr',cp.stderr)]:(OUT/(r['name']+'.'+k+'.bin')).write_bytes(v)
  rec=dict(name=r['name'],command=cmd,request_number=1,free_before_bytes=free,required_free_bytes=required,returncode=cp.returncode,stdout=cp.stdout.decode('utf8','backslashreplace'),stderr=cp.stderr.decode('utf8','backslashreplace'),saved_bytes=part.stat().st_size if part.exists() else 0,elapsed_seconds=time.monotonic()-t,verified=False)
  result['attempts'].append(rec);result['network_charge_bytes']+=r['size']+1
  try:result['reported_payload_bytes']+=int(cp.stdout.split()[-1])
  except (ValueError,IndexError):pass
  if cp.returncode!=0:
   result['transfer_failures']+=1;raise RuntimeError('FIRST_TRANSFER_FAILURE_STOP')
  assert cp.stdout.split()[0]==b'200','HTTP_IDENTITY_CONFLICT'
  assert part.stat().st_size==r['size'] and sha(part)==r['sha256'],'ARTIFACT_IDENTITY_CONFLICT'
  with zipfile.ZipFile(part) as z:
   info=z.infolist();assert z.testzip() is None,'ZIP_CRC_FAILURE'
  dest=RUN/r['filename'];part.rename(dest);rec['verified']=True;result['network_charge_bytes']-=1
  result['verified'].append(dict(path=dest.relative_to(ROOT).as_posix(),bytes=r['size'],sha256=r['sha256'],zip_expanded_bytes=sum(i.file_size for i in info),zip_members=len(info),zip_crc_pass=True))
  write('DOWNLOAD.json',result);print(r['name'],'VERIFIED',flush=True)
 result['status']='ALL_13_ACQUIRED'
except Exception as e:result['status']='STOPPED';result['reason']=type(e).__name__+': '+str(e)
result.update(phase_closed=True,elapsed_seconds=time.monotonic()-began,final_free_bytes=shutil.disk_usage('C:/').free,known_expansion_bytes=148335797+sum(v['zip_expanded_bytes'] for v in result['verified']),missing_names=[r['name'] for r in rows if r['filename'] not in {Path(v['path']).name for v in result['verified']}])
write('DOWNLOAD.json',result)
(OUT/'REPORT.md').write_text('# Smol acquisition070 resume001\n\nRoot authorized continuation after B2 NTFS compression provided new free-space evidence. Original070 zero-request stop evidence remains unchanged. Read original project AGENTS/research skill/science/runtime/project-map/OpsPipeline during070; scope and rules unchanged. Root owns shared/Git/provider. No extraction, install, model/native call, provider mutation, credentials, cleanup or Git action.\n\n'+f"Status {result['status']}: {result.get('reason','none')}. Actual requests {len(result['attempts'])}, verified new wheels {len(result['verified'])}, transfer failures {result['transfer_failures']}, payload reported {result['reported_payload_bytes']} B, conservative network charge {result['network_charge_bytes']} B. Every requested URL used at most once; no internal retry, redirect following, HEAD or metadata requests. TLS1.2 min/max and HTTP1.1 were set only on the curl child command; standard certificate validation retained. Raw headers/stdout/stderr and failed partials retained. Successful artifacts pass original size/SHA and ZIP CRC plus central-directory counts. Nine prior wheels rehashed unchanged.\n\n"+f"Per-request actual C free checked against3GiB floor +36450000 existing temporary reserve +148335797 prior known expansion +newly known expansion +rounded expected payload +262144 evidence headroom. Current known expansion {result['known_expansion_bytes']} B; last check in DOWNLOAD.json. Missing names: {', '.join(result['missing_names']) or 'none'}. Final free sample {result['final_free_bytes']} B.\n\n"+'Accounting retains original512MiB; inherited348165665 B already includes original070 charge57344 B, which is not charged again. This resume has only83828736 B of original80MiB combined phase ceiling. Success network charge is exact expected payload; failure is expected full size+1 even if saved fewer bytes. All new resume source/reports/wheels/partials use per-file4096-byte disk estimates; protocol overhead is unmeasured under inherited convention. Exact ledger is BUDGET.json.\n\n'+'Installation is not authorized. Known ZIP expansion is a lower bound, not an install upper bound; any missing ZIP expansions, installer staging/temporary bound and dynamic/lazy closure remain unresolved. No readiness or student-learning claim. Successfully collected wheels must be reused by path/hash; do not redownload them. Failed URL cannot be retried in this phase. BACKUP_WHITELIST.json includes only resume source/reports, excludes runtime wheels and unchanged parent evidence. No cloud-backup claim.\n',encoding='utf8')
for n in ('BUDGET.json','DELIVERY_SHA256.json','BACKUP_WHITELIST.json'):write(n,{})
for _ in range(4):
 write('BACKUP_WHITELIST.json',{'files':[p.relative_to(ROOT).as_posix() for p in files() if RUN not in p.parents],'excluded':['all runtime payloads','all unchanged original070 and earlier inputs']})
 write('BUDGET.json',dict(original_limit_bytes=536870912,inherited_remaining_conservative_bytes=348165665,prior070_charge_not_recharged_bytes=57344,remaining_phase_cap_at_start_bytes=83828736,new_network_charged_upper_bytes=result['network_charge_bytes'],new_payload_reported_bytes=result['reported_payload_bytes'],new_disk_logical_bytes=sum(p.stat().st_size for p in files()),new_disk_cluster_rounded_estimate_bytes=disk(),new_combined_cost_bytes=result['network_charge_bytes']+disk(),remaining_conservative_bytes=348165665-result['network_charge_bytes']-disk(),total070_charge_bytes=57344+result['network_charge_bytes']+disk(),phase_cap_remaining_bytes=83828736-result['network_charge_bytes']-disk(),http_requests=len(result['attempts']),transfer_failures=result['transfer_failures'],phase_closed=True,installation_attempts=0,native_probe_attempts=0))
 write('DELIVERY_SHA256.json',{'files':[dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for p in files() if p.name!='DELIVERY_SHA256.json']})
assert read(OUT/'BUDGET.json')['new_disk_cluster_rounded_estimate_bytes']==disk()
assert result['network_charge_bytes']+disk()<=83828736
for v in read(OUT/'INPUT_SHA256.json')['files']:assert sha(ROOT/v['path'])==v['sha256']
print(json.dumps({'result':result['status'],'reason':result.get('reason'),'budget':read(OUT/'BUDGET.json')}),flush=True)
