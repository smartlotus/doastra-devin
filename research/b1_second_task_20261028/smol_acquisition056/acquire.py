from pathlib import Path
import hashlib,json,shutil,subprocess,time,zipfile,re
ROOT=Path(__file__).resolve().parents[3]
CODE=Path(__file__).parent
OUT=ROOT/'reports/b1_second_task_20261028/smol_acquisition056'
RUN=ROOT/'.runtime/smol_acquisition056'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def write(n,v): (OUT/n).write_text(json.dumps(v,indent=2)+'\n',encoding='utf8')
def files(): return [p for b in (CODE,OUT,RUN) for p in b.rglob('*') if p.is_file()]
def disk(): return sum((p.stat().st_size+4095)//4096*4096 for p in files())
assert OUT.exists() and RUN.exists(),'OWNER_CONFLICT'
assert not list(RUN.iterdir())
assert json.loads((OUT/'DOWNLOAD.json').read_text(encoding='utf8'))['attempts']==[]
pre=OUT/'preflight_failure';pre.mkdir()
for old in list(OUT.iterdir()):
 if old.is_file(): old.rename(pre/old.name)
prior=json.loads((ROOT/'reports/b1_second_task_20261028/smol_cpu053/DOWNLOAD.json').read_text(encoding='utf8'))
budget=json.loads((ROOT/'reports/b1_second_task_20261028/smol_acquisition055/BUDGET.json').read_text(encoding='utf8'))
assert budget['remaining_conservative_bytes']==348759405 and budget['http_requests']==0
names=['deepdiff','einops','mergedeep','packaging','typing-inspect']
selection=json.loads((ROOT/'reports/b1_second_task_20261028/smol_dependency054/SELECTION.json').read_text(encoding='utf8'))
rows=[next(r for r in selection['rows'] if r['name']==n) for n in names]
result=dict(owner='/root/smol_acquisition056',status='PREFLIGHT',attempts=[],verified=[],network_charge_bytes=0,failures=0,initial_free_bytes=shutil.disk_usage('C:/').free,previous_verified_count=len(prior['verified']),candidates=[{k:r[k] for k in ('name','filename','url','size','sha256','metadata_evidence')} for r in rows])
began=time.monotonic()
try:
 for r in rows:
  assert r['status']=='REQUIRED_IMPORT'
  assert r['filename'] not in {Path(v['path']).name for v in prior['verified']}
  e=r['metadata_evidence'];p=ROOT/e['path']
  assert p.stat().st_size==e['bytes'] and sha(p)==e['sha256'],'METADATA_IDENTITY_CONFLICT'
  assert any(x['filename']==r['filename'] and x['size']==r['size'] and x['url']==r['url'] and x['digests']['sha256']==r['sha256'] and x.get('yanked') is False for x in json.loads(p.read_text(encoding='utf8'))['urls']),'METADATA_CONFLICT'
  assert r['url'].startswith('https://files.pythonhosted.org/')
 write('DOWNLOAD.json',result)
 for r in rows:
  if result['failures']>=2: raise RuntimeError('SECOND_TRANSFER_FAILURE_STOP')
  free=shutil.disk_usage('C:/').free
  projected=(r['size']+4095)//4096*4096+262144
  assert free>=3221225472+36450000+projected,'SPACE_STOP'
  assert result['network_charge_bytes']+disk()+r['size']+1+projected<=8388608,'PHASE_CAP'
  timeout=min(20,120-(time.monotonic()-began)-2)
  assert timeout>0,'PHASE_DEADLINE'
  part=RUN/(r['filename']+'.partial');header=OUT/(r['name']+'.headers.bin')
  cmd=['curl.exe','--silent','--show-error','--fail','--proto','=https','--connect-timeout','8','--max-time',str(timeout),'--max-filesize',str(r['size']),'--dump-header',str(header),'--output',str(part),'--write-out','%{http_code} %{size_download}',r['url']]
  t=time.monotonic()
  try: cp=subprocess.run(cmd,capture_output=True,timeout=timeout+0.5)
  except subprocess.TimeoutExpired as ex: cp=subprocess.CompletedProcess(cmd,124,ex.stdout or b'',ex.stderr or b'')
  for k,v in [('stdout',cp.stdout),('stderr',cp.stderr)]: (OUT/(r['name']+'.'+k+'.bin')).write_bytes(v)
  rec=dict(name=r['name'],command=cmd,request_number=1,free_before_bytes=free,required_free_bytes=3221225472+36450000+projected,returncode=cp.returncode,stdout=cp.stdout.decode('utf8','backslashreplace'),stderr=cp.stderr.decode('utf8','backslashreplace'),saved_bytes=part.stat().st_size if part.exists() else 0,elapsed_seconds=time.monotonic()-t,verified=False)
  result['attempts'].append(rec);result['network_charge_bytes']+=r['size']+1
  if cp.returncode!=0:
   result['failures']+=1
  else:
   assert cp.stdout.split()[0]==b'200','HTTP_IDENTITY_CONFLICT'
   assert part.stat().st_size==r['size'] and sha(part)==r['sha256'],'ARTIFACT_IDENTITY_CONFLICT'
   with zipfile.ZipFile(part) as z: infos=z.infolist()
   dest=RUN/r['filename'];part.rename(dest)
   rec['verified']=True;result['network_charge_bytes']-=1
   result['verified'].append(dict(path=dest.relative_to(ROOT).as_posix(),bytes=r['size'],sha256=r['sha256'],zip_expanded_bytes=sum(i.file_size for i in infos),zip_members=len(infos)))
  write('DOWNLOAD.json',result)
  print(r['name'],rec['returncode'],rec['verified'],flush=True)
  if result['failures']>=2: raise RuntimeError('SECOND_TRANSFER_FAILURE_STOP')
 result['status']='FIVE_REQUEST_SEQUENCE_COMPLETE'
except Exception as ex: result['status']='STOPPED';result['reason']=type(ex).__name__+': '+str(ex)
result.update(elapsed_seconds=time.monotonic()-began,final_free_bytes=shutil.disk_usage('C:/').free,phase_closed=True)
write('DOWNLOAD.json',result)
(OUT/'REPORT.md').write_text('# Smol acquisition056\n\nExclusive owner /root/smol_acquisition056; Root owns Git/shared/provider state. Read project AGENTS, doastra-research, runtime-capabilities, project-map, pipeline-ops and mapped Ops PROJECT/PROTOCOL/workflow. No competing task directory/worker observed. Shared checkout remains dirty on codex/n20-repair-20261012; no Git mutation.\n\nSelected five required missing small wheels from existing054; original metadata size/hash/URL/non-yanked validated locally. Initial local preflight failed on Windows implicit GBK decoding before HTTP; preserved in preflight_failure and corrected to explicit UTF-8 within056. No metadata or HEAD network requests. Old five verified wheels reused by reference only.\n\nStatus: '+result['status']+'; reason: '+result.get('reason','none')+'. Requests: '+str(len(result['attempts']))+'; successes: '+str(len(result['verified']))+'; transfer failures: '+str(result['failures'])+'. See DOWNLOAD.json and byte-preserved stdout/stderr/headers. SHA and ZIP central directory checked for new successes; no extraction.\n\n055 space STOP and zero-network record unchanged. New space evidence permits bounded056 only, not a general network recovery claim. No installation, native/model probe, environment/provider/credential modification, cleanup, process termination, or next phase. Original 512MiB budget retained. Delivery ends stopped; remaining packages and install readiness unresolved.\n',encoding='utf8')
b=dict(original_limit_bytes=536870912,inherited_remaining_conservative_bytes=348759405,new_phase_cap_bytes=8388608,new_network_charged_upper_bytes=result['network_charge_bytes'],http_requests=len(result['attempts']),transfer_failures=result['failures'],phase_closed=True,installation_attempts=0,native_probe_attempts=0)
write('BUDGET.json',b);write('DELIVERY_SHA256.json',{})
for _ in range(3):
 b.update(new_disk_logical_bytes=sum(p.stat().st_size for p in files()),new_disk_cluster_rounded_estimate_bytes=disk(),remaining_conservative_bytes=348759405-result['network_charge_bytes']-disk(),new_combined_cost_bytes=result['network_charge_bytes']+disk())
 write('BUDGET.json',b)
 write('DELIVERY_SHA256.json',dict(files=[dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for p in files() if p.name!='DELIVERY_SHA256.json']))
assert b['new_combined_cost_bytes']<=8388608
print(json.dumps(b),flush=True)

