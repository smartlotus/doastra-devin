"""Single authorized076: at most three distinct <=1MiB pyarrow tail ranges."""
from pathlib import Path
import json,hashlib,shutil,time,datetime,ssl,http.client,urllib.parse,zipfile,io
R=Path(__file__).resolve().parents[3];C=Path(__file__).parent;O=R/'reports/b1_second_task_20261028/smol_acquisition076';D=R/'.runtime/smol_acquisition076';P=R/'reports/b1_second_task_20261028/smol_acquisition072'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(n,v):(O/n).write_text(json.dumps(v,indent=2)+'\n',encoding='utf8')
def rounded(n):return (n+4095)//4096*4096
def files():return sorted(p for b in (C,O,D) for p in b.rglob('*') if p.is_file())
def disk():return sum(rounded(p.stat().st_size) for p in files())
def gate(status,pairs,start,end,total,etag):
 h={}
 for k,v in pairs:h.setdefault(k.lower(),[]).append(v)
 def exact(k,v):
  if h.get(k)!=[v]:raise ValueError('REJECT_'+k)
 if status!=206:raise ValueError('REJECT_STATUS')
 exact('content-range',f'bytes {start}-{end}/{total}');exact('content-length',str(end-start+1));exact('etag',etag)
 if etag.startswith('W/') or 'transfer-encoding' in h or h.get('content-encoding',['identity'])!=['identity']:raise ValueError('REJECT_ENCODING_VALIDATOR')
 return True

def copy_gated(response,sink,start,end,total,etag,before,after):
 gate(response.status,response.getheaders(),start,end,total,etag)
 count=0;expected=end-start+1
 while count<expected:
  before();block=response.read(min(65536,expected-count))
  if not block:raise EOFError('TRUNCATED_RANGE')
  sink.write(block);count+=len(block);after(block)
 return count

def fixtures(ranges,total,etag):
 cases=[]
 for start,end in ranges:
  base=[('Content-Range',f'bytes {start}-{end}/{total}'),('Content-Length',str(end-start+1)),('ETag',etag)]
  for name,status,headers in [('200',200,base),('wrong-range',206,[(k,f'bytes {start+1}-{end}/{total}' if k=='Content-Range' else v) for k,v in base]),('wrong-length',206,[(k,str(end-start+2) if k=='Content-Length' else v) for k,v in base]),('changed-etag',206,[(k,'"wrong"' if k=='ETag' else v) for k,v in base])]:
   class Fake:
    calls=0
    def getheaders(self):return headers
    def read(self,n):self.calls+=1;raise AssertionError('READ_BEFORE_GATE')
   f=Fake();f.status=status;sink=io.BytesIO()
   try:copy_gated(f,sink,start,end,total,etag,lambda:None,lambda x:None)
   except ValueError as e:reason=str(e)
   else:raise AssertionError('BAD_ACCEPT')
   assert f.calls==0 and sink.getvalue()==b'';cases.append(dict(range=[start,end],case=name,passed=True,body_read_calls=0,reason=reason))
  assert gate(206,base,start,end,total,etag)
 return dict(cases=cases,valid_headers_passed=len(ranges),same_function_as_live=True)

assert not (O/'DOWNLOAD.json').exists() and not list(D.iterdir()),'NO_RERUN'
began=time.monotonic();deadline=began+180
budget=read(P/'BUDGET.json');assert budget['remaining_conservative_bytes']==262224869
freeze=read(P/'FREEZE.json');row=next(x for x in freeze['rows'] if x['name']=='pyarrow');total=row['size'];assert total==25781491
source=R/'.runtime/smol_acquisition072'/ (row['filename']+'.assembly');source_size=source.stat().st_size;source_sha=sha(source)
assert source_size==23526884 and source_sha=='a74cc26d2d4863b57e885c9809fdaa59b79df35960613ec4c1f81e5123bf225f'
assert any(x['path']==source.relative_to(R).as_posix() and x['bytes']==source_size and x['sha256']==source_sha for x in read(P/'DELIVERY_SHA256.json')['files'])
etag=freeze['if_range'];assert etag=='"6492d0928546e0321da8b3e8c3955663"'
ranges=[(start,min(start+1048576,total)-1) for start in range(source_size,total,1048576)];assert 1<=len(ranges)<=3
inputs=[P/'FREEZE.json',P/'BUDGET.json',P/'DOWNLOAD.json',P/'DELIVERY_SHA256.json',P/'INVENTORY.json',source]
write('INPUT_SHA256.json',{'files':[dict(path=p.relative_to(R).as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for p in inputs]})
write('FREEZE.json',dict(owner='/root/smol_acquisition070',stage='acquisition076',observed_at=datetime.datetime.now().astimezone().isoformat(),inherited_remaining_bytes=262224869,original_limit_bytes=536870912,stage_combined_cap_bytes=41943040,wall_limit_seconds=180,max_requests=3,chunk_max_bytes=1048576,first_failure_stop=True,retry=False,redirect=False,source=dict(path=source.relative_to(R).as_posix(),bytes=source_size,sha256=source_sha),artifact=row,etag=etag,ranges=[dict(start=s,end=e,bytes=e-s+1) for s,e in ranges],missing_tail_bytes=total-source_size,initial_free_bytes=shutil.disk_usage('C:/').free,disk_floor_bytes=3221225472,known_expansion_bytes=170798396,temporary_reserve_bytes=36450000,transport='HTTPSConnection HTTP1.1; TLS1.2 min/max; default hostname/certificate verification; strict headers before body'))
write('OFFLINE_TESTS.json',fixtures(ranges,total,etag))
result=dict(status='PREFLIGHT',attempts=[],network_charge_bytes=0,body_read_and_saved_bytes=0,confirmed_offset=source_size,failures=0,verified=[],space_checks=[])
write('DOWNLOAD.json',result)
assembly=D/(row['filename']+'.assembly')
fixed=3221225472+170798396+36450000
context=ssl.create_default_context();context.minimum_version=ssl.TLSVersion.TLSv1_2;context.maximum_version=ssl.TLSVersion.TLSv1_2;context.set_alpn_protocols(['http/1.1']);assert context.check_hostname and context.verify_mode==ssl.CERT_REQUIRED
try:
 free=shutil.disk_usage('C:/').free;required=fixed+rounded(total)+262144
 result['space_checks'].append(dict(stage='before_copy',free_bytes=free,required_bytes=required));assert free>=required,'SPACE_STOP_BEFORE_COPY'
 assert disk()+rounded(total)+(total-source_size)+3+262144<=41943040,'STAGE_CAP_BEFORE_COPY'
 shutil.copyfile(source,assembly)
 for index,(start,end) in enumerate(ranges):
  assert assembly.stat().st_size==start and result['confirmed_offset']==start,'OFFSET_CONFLICT'
  expected=end-start+1;free=shutil.disk_usage('C:/').free;remaining_alloc=max(0,rounded(total)-rounded(assembly.stat().st_size));required=fixed+remaining_alloc+262144
  result['space_checks'].append(dict(stage=f'before_range{index+1}',free_bytes=free,required_bytes=required,remaining_allocation_bytes=remaining_alloc));assert free>=required,'SPACE_STOP'
  assert result['network_charge_bytes']+disk()+expected+1+remaining_alloc+262144<=41943040,'STAGE_CAP'
  assert deadline-time.monotonic()>3,'STAGE_DEADLINE'
  u=urllib.parse.urlsplit(row['url']);assert u.scheme=='https' and u.hostname=='files.pythonhosted.org'
  req={'Accept-Encoding':'identity','Range':f'bytes={start}-{end}','If-Range':etag,'User-Agent':'doastraforgpt-acquisition076'}
  rec=dict(number=index+1,url=row['url'],range_start=start,range_end=end,expected_bytes=expected,request_headers=req,body_bytes=0,headers_accepted=False,confirmed=False)
  result['attempts'].append(rec);result['network_charge_bytes']+=expected+1;write('DOWNLOAD.json',result)
  h=hashlib.sha256();started=time.monotonic();conn=http.client.HTTPSConnection(u.hostname,context=context,timeout=min(45,deadline-time.monotonic()-2))
  try:
   conn.request('GET',urllib.parse.urlunsplit(('','',u.path,u.query,'')),headers=req);response=conn.getresponse();pairs=response.getheaders();rec['status']=response.status;rec['tls_version']=conn.sock.version() if conn.sock else None
   write(f'range{index+1}.headers.json',dict(status=response.status,headers=pairs))
   gate(response.status,pairs,start,end,total,etag);rec['headers_accepted']=True
   def before():
    remaining=deadline-time.monotonic()-2
    if remaining<=0:raise TimeoutError('STAGE_DEADLINE')
    if conn.sock:conn.sock.settimeout(min(40,remaining))
   def after(block):h.update(block);rec['body_bytes']+=len(block);result['body_read_and_saved_bytes']+=len(block)
   with assembly.open('ab') as sink:
    copy_gated(response,sink,start,end,total,etag,before,after);sink.flush()
   assert rec['body_bytes']==expected and assembly.stat().st_size==end+1,'RANGE_LENGTH_CONFLICT'
   result['confirmed_offset']=end+1;rec['confirmed']=True;result['network_charge_bytes']-=1
  except Exception as e:rec['error']=type(e).__name__+': '+str(e);result['failures']+=1;raise
  finally:
   conn.close();rec.update(body_sha256=h.hexdigest(),confirmed_offset=result['confirmed_offset'],elapsed_seconds=time.monotonic()-started)
   write(f'range{index+1}.json',rec);write('DOWNLOAD.json',result)
  print('range',index+1,'CONFIRMED',result['confirmed_offset'],flush=True)
 assert assembly.stat().st_size==total and sha(assembly)==row['sha256'],'FULL_ARTIFACT_IDENTITY_CONFLICT'
 with zipfile.ZipFile(assembly) as z:
  info=z.infolist();assert z.testzip() is None,'ZIP_CRC_FAILURE'
 dest=D/row['filename'];assembly.rename(dest)
 result['verified'].append(dict(path=dest.relative_to(R).as_posix(),bytes=total,sha256=row['sha256'],zip_expanded_bytes=sum(x.file_size for x in info),zip_members=len(info),zip_crc_pass=True))
 result['status']='PYARROW_COMPLETE'
except Exception as e:result['status']='STOPPED';result['reason']=type(e).__name__+': '+str(e)
new_expansion=sum(v['zip_expanded_bytes'] for v in result['verified']);finalfree=shutil.disk_usage('C:/').free
result.update(phase_closed=True,elapsed_seconds=time.monotonic()-began,final_free_bytes=finalfree,known_expansion_bytes=170798396+new_expansion,required_fixed_space_after_verification_bytes=fixed+new_expansion,space_reserve_after_verification_pass=finalfree>=fixed+new_expansion,complete_wheel_count=15+len(result['verified']),other_six_urls_requested=False,installation_attempts=0,native_probe_attempts=0)
if assembly.exists():result['retained_assembly']=dict(path=assembly.relative_to(R).as_posix(),bytes=assembly.stat().st_size,sha256=sha(assembly))
write('DOWNLOAD.json',result)
oldinv=read(P/'INVENTORY.json');write('INVENTORY.json',dict(inherited15=oldinv['inherited15'],new_verified=result['verified'],complete_wheel_count=result['complete_wheel_count'],known_expansion_bytes=result['known_expansion_bytes'],remaining_six=[x for x in freeze['rows'] if x['name']!='pyarrow'],pyarrow_complete=bool(result['verified']),installation_admitted=False))
(O/'REPORT.md').write_text('# Smol acquisition076\n\nRoot authorized one independent40MiB/180s phase, at most3 distinct sequential <=1MiB ranges on the same original pyarrow URL. No retry, redirect, other6URLs, install, extraction, model/native probe, provider/credential/Git/shared-state mutation. Original070/072 records and partials preserved. Project AGENTS/research/science/runtime/project-map/OpsPipeline read in this context; no old15wheel CRC or rehash repeated.\n\n'+f"Source072assembly {source_size} B SHA256 {source_sha}; exact missing tail {total-source_size} B. Range lengths: {', '.join(str(e-s+1) for s,e in ranges)}. Actual status {result['status']}; reason {result.get('reason','none')}; requests {len(result['attempts'])}, body saved {result['body_read_and_saved_bytes']} B, conservative network charge {result['network_charge_bytes']} B, confirmed offset {result['confirmed_offset']}. Complete inventory {result['complete_wheel_count']}.\n\n"+'Same live gated-copy function passed12 offline rejection cases (status200, wrong range/length/ETag for each planned range), each with zero body-read calls and zero saved bytes. Actual requests set verified TLS1.2 min/max and HTTP1.1. Only206 with exact Content-Range/Content-Length/strongETag is admitted before any explicit body read/write. Lower-level socket buffering is unmeasured; saved body bytes are not wire bytes. Each request receipt persists body count/SHA and confirmed offset; failed ranges retain written bytes without claiming confirmed advancement.\n\n'+f"Every request remeasured3GiB floor+known expansion170798396+temp36450000+remaining full allocation+262144 evidence headroom. Copy preflight and per-range samples are in DOWNLOAD.json. Final free {finalfree} B, known expansion {result['known_expansion_bytes']} B, required floor+known expansion+temp {fixed+new_expansion} B; postverification reserve PASS={result['space_reserve_after_verification_pass']}.\n\n"+'A completed artifact is accepted only after original full size/SHA and ZIPCRC. If updated expansion reserve fails, the verified artifact is retained but further work and installation are prohibited. Regardless, this phase terminates here; full installation temporary upper bound and the six remaining ZIP expansions are unresolved. No learning/readiness claim.\n\n'+'Original512MiB remaining262224869 B inherited without resetting or refunding partial charges. Failure network is requested range size+1; successful range is exact body size. New source/evidence/runtime disk is estimated in per-file4096-byte units. BUDGET.json carries final cumulative balance. INPUT_SHA256 rechecked unchanged after execution; backup whitelist excludes runtime; local delivery manifest includes payload fingerprints. No cloud backup claim.\n',encoding='utf8')
for name in ('BUDGET.json','BACKUP_WHITELIST.json','DELIVERY_SHA256.json'):write(name,{})
for _ in range(4):
 write('BACKUP_WHITELIST.json',{'files':[p.relative_to(R).as_posix() for p in files() if D not in p.parents],'excluded':['all runtime wheels/assemblies/partials','all previous unchanged evidence']})
 write('BUDGET.json',dict(original_limit_bytes=536870912,inherited_remaining_conservative_bytes=262224869,new_stage_cap_bytes=41943040,new_network_charged_upper_bytes=result['network_charge_bytes'],new_body_saved_bytes=result['body_read_and_saved_bytes'],new_disk_logical_bytes=sum(p.stat().st_size for p in files()),new_disk_cluster_rounded_estimate_bytes=disk(),new_combined_cost_bytes=result['network_charge_bytes']+disk(),remaining_conservative_bytes=262224869-result['network_charge_bytes']-disk(),stage_remaining_bytes=41943040-result['network_charge_bytes']-disk(),http_requests=len(result['attempts']),failures=result['failures'],phase_closed=True,installation_attempts=0,native_probe_attempts=0))
 write('DELIVERY_SHA256.json',{'files':[dict(path=p.relative_to(R).as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for p in files() if p.name!='DELIVERY_SHA256.json']})
assert read(O/'BUDGET.json')['new_disk_cluster_rounded_estimate_bytes']==disk()
assert result['network_charge_bytes']+disk()<=41943040
for v in read(O/'INPUT_SHA256.json')['files']:assert sha(R/v['path'])==v['sha256']
print(json.dumps({'status':result['status'],'reason':result.get('reason'),'budget':read(O/'BUDGET.json'),'space_reserve_pass':result['space_reserve_after_verification_pass']}),flush=True)
