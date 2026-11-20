"""One-shot, header-gated public PyPI collection. No installer or retry path."""
from pathlib import Path
import json,hashlib,shutil,time,datetime,ssl,http.client,urllib.parse,io,zipfile
ROOT=Path(__file__).resolve().parents[3];CODE=Path(__file__).parent
OUT=ROOT/'reports/b1_second_task_20261028/smol_acquisition072';RUN=ROOT/'.runtime/smol_acquisition072'
PRE=ROOT/'reports/b1_second_task_20261028/smol_acquisition070/resume_feasibility001'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf8'))
def write(n,v):(OUT/n).write_text(json.dumps(v,indent=2)+'\n',encoding='utf8')
def rounded(n):return (n+4095)//4096*4096
def files():return sorted(p for b in (CODE,OUT,RUN) for p in b.rglob('*') if p.is_file())
def disk():return sum(rounded(p.stat().st_size) for p in files())
def validate_headers(status,pairs,expected_length,is_range,etag):
 headers={}
 for k,v in pairs:headers.setdefault(k.lower(),[]).append(v)
 def one(k):
  values=headers.get(k,[])
  if len(values)!=1:raise ValueError('HEADER_COUNT_'+k)
  return values[0]
 if status!=(206 if is_range else 200):raise ValueError('HTTP_STATUS_REJECT')
 if one('content-length')!=str(expected_length):raise ValueError('CONTENT_LENGTH_REJECT')
 if 'transfer-encoding' in headers:raise ValueError('TRANSFER_ENCODING_REJECT')
 if headers.get('content-encoding',['identity'])!=['identity']:raise ValueError('CONTENT_ENCODING_REJECT')
 if is_range:
  if one('content-range')!='bytes 11075044-25781490/25781491':raise ValueError('CONTENT_RANGE_REJECT')
  if one('etag')!=etag or etag.startswith('W/'):raise ValueError('ETAG_REJECT')
 return True

def gated_copy(response,sink,expected_length,is_range,etag,before_read,after_chunk):
 # This function, used for real responses and fixtures, cannot reach read before validation.
 validate_headers(response.status,response.getheaders(),expected_length,is_range,etag)
 count=0
 while count<expected_length:
  before_read()
  block=response.read(min(65536,expected_length-count))
  if not block:raise EOFError('TRUNCATED_BODY')
  sink.write(block);count+=len(block);after_chunk(len(block))
 return count

def test_gate(etag):
 base=[('Content-Length','14706447'),('Content-Range','bytes 11075044-25781490/25781491'),('ETag',etag)]
 cases=[('reject200',200,base),('reject_wrong_range',206,[(k,'bytes 0-14706446/25781491' if k=='Content-Range' else v) for k,v in base]),('reject_changed_etag',206,[(k,'"changed"' if k=='ETag' else v) for k,v in base]),('reject_wrong_length',206,[(k,'14706446' if k=='Content-Length' else v) for k,v in base]),('reject_weak_etag',206,[(k,'W/'+v if k=='ETag' else v) for k,v in base])]
 records=[]
 for name,status,pairs in cases:
  class Response:
   calls=0
   def getheaders(self):return pairs
   def read(self,n):self.calls+=1;raise AssertionError('BODY_READ_BEFORE_REJECTION')
  response=Response();response.status=status;sink=io.BytesIO()
  try:gated_copy(response,sink,14706447,True,etag,lambda:None,lambda n:None)
  except ValueError as e:reason=str(e)
  else:raise AssertionError('BAD_RESPONSE_ACCEPTED')
  assert response.calls==0 and sink.getvalue()==b''
  records.append(dict(name=name,passed=True,body_read_calls=0,body_saved_bytes=0,reason=reason))
 assert validate_headers(206,base,14706447,True,etag)
 return dict(cases=records,valid_range_headers_accepted=True,scope='Same gate as actual transfer; rejected response body is never explicitly read or saved; TLS/socket may buffer bytes below application layer')

assert not (OUT/'DOWNLOAD.json').exists() and not list(RUN.iterdir()),'NO_RERUN'
began=time.monotonic();deadline=began+300
a=read(PRE/'ANALYSIS.json');prior=read(PRE/'BUDGET.json');assert prior['remaining_conservative_bytes']==300532469
rows=[a['original_artifact']]+a['remaining_six'];assert len(rows)==7
partial=ROOT/a['partial']['path'];assert partial.stat().st_size==11075044 and sha(partial)==a['partial']['sha256']
etag=a['observed_headers']['etag'];assert etag=='"6492d0928546e0321da8b3e8c3955663"'
old=read(PRE/'INPUT_SHA256.json')['old_inventory_only_no_rehash_no_crc'];assert len(old)==15
inputs=[PRE/'ANALYSIS.json',PRE/'BUDGET.json',PRE/'INPUT_SHA256.json',partial]
for r in rows:
 p=ROOT/r['metadata_evidence']['path'];e=r['metadata_evidence'];assert p.stat().st_size==e['bytes'] and sha(p)==e['sha256']
 assert any(x['filename']==r['filename'] and x['size']==r['size'] and x['url']==r['url'] and x['digests']['sha256']==r['sha256'] and x.get('yanked') is False for x in read(p)['urls']);inputs.append(p)
write('INPUT_SHA256.json',{'files':[dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(set(inputs))],'inherited15_inventory_no_rehash_or_crc':old})
write('OFFLINE_TESTS.json',test_gate(etag))
write('FREEZE.json',dict(owner='/root/smol_acquisition070',stage='acquisition072',observed_at=datetime.datetime.now().astimezone().isoformat(),original_limit_bytes=536870912,inherited_remaining_bytes=300532469,stage_combined_cap_bytes=83886080,stage_wall_limit_seconds=300,maximum_payload_requests=7,first_failure_stop=True,retry=False,redirect=False,transport='Python HTTPSConnection HTTP1.1 TLS1.2 min/max; default certificate and hostname validation; application body reads gated by exact response headers',rows=rows,partial=dict(path=partial.relative_to(ROOT).as_posix(),bytes=partial.stat().st_size,sha256=sha(partial)),range_header='bytes=11075044-',if_range=etag,disk_floor_bytes=3221225472,known_expansion_reserve_bytes=170798396,temporary_reserve_bytes=36450000,initial_free_bytes=shutil.disk_usage('C:/').free,assembly='Copy original partial once into new assembly; append accepted suffix, retain original partial unchanged',failed_network_charge='Expected requested body size+1; all new files cluster-rounded4096, no refund of historical charges',inherited_inventory_count=15))
result=dict(status='PREFLIGHT',attempts=[],verified=[],network_charge_bytes=0,body_read_and_saved_bytes=0,failures=0)
write('DOWNLOAD.json',result)
context=ssl.create_default_context();context.minimum_version=ssl.TLSVersion.TLSv1_2;context.maximum_version=ssl.TLSVersion.TLSv1_2;context.set_alpn_protocols(['http/1.1'])
assert context.verify_mode==ssl.CERT_REQUIRED and context.check_hostname
try:
 for index,r in enumerate(rows):
  range_request=index==0;expected=r['size']-11075044 if range_request else r['size']
  free=shutil.disk_usage('C:/').free;known=170798396+sum(v['zip_expanded_bytes'] for v in result['verified']);allocation=rounded(r['size'])+262144;required=3221225472+known+36450000+allocation
  result['last_space_check']=dict(name=r['name'],free_bytes=free,required_bytes=required,known_expansion_reserve_bytes=known,projected_allocation_and_evidence_bytes=allocation)
  assert free>=required,'SPACE_STOP'
  assert result['network_charge_bytes']+disk()+expected+1+allocation<=83886080,'STAGE_CAP'
  assert result['network_charge_bytes']+disk()+expected+1+allocation<=300532469,'ORIGINAL_CAP'
  assert deadline-time.monotonic()>5,'STAGE_DEADLINE'
  assembly=RUN/(r['filename']+'.assembly')
  if range_request:shutil.copyfile(partial,assembly)
  url=urllib.parse.urlsplit(r['url']);assert url.scheme=='https' and url.hostname=='files.pythonhosted.org' and not url.username and not url.password
  request_headers={'Accept-Encoding':'identity','User-Agent':'doastraforgpt-bounded-acquisition072'}
  if range_request:request_headers.update({'Range':'bytes=11075044-','If-Range':etag})
  rec=dict(name=r['name'],url=r['url'],request_number=1,request_headers=request_headers,expected_body_bytes=expected,free_before_bytes=free,required_free_bytes=required,body_bytes=0,verified=False,headers_accepted=False)
  result['attempts'].append(rec);result['network_charge_bytes']+=expected+1
  write('DOWNLOAD.json',result)
  started=time.monotonic();conn=http.client.HTTPSConnection(url.hostname,timeout=min(120,deadline-time.monotonic()-2),context=context)
  try:
   conn.request('GET',urllib.parse.urlunsplit(('', '',url.path,url.query,'')),headers=request_headers)
   response=conn.getresponse();pairs=response.getheaders();rec['status']=response.status;rec['response_headers']=pairs
   rec['tls_version']=conn.sock.version() if conn.sock else None
   write(r['name']+'.headers.json',dict(status=response.status,version=response.version,headers=pairs))
   validate_headers(response.status,pairs,expected,range_request,etag);rec['headers_accepted']=True
   def before_read():
    remaining=deadline-time.monotonic()-2
    if remaining<=0:raise TimeoutError('STAGE_DEADLINE')
    if conn.sock:conn.sock.settimeout(min(60,remaining))
   def after_chunk(n):
    rec['body_bytes']+=n;result['body_read_and_saved_bytes']+=n
   with assembly.open('ab' if range_request else 'xb') as sink:gated_copy(response,sink,expected,range_request,etag,before_read,after_chunk)
   assert assembly.stat().st_size==r['size'] and sha(assembly)==r['sha256'],'ARTIFACT_IDENTITY_CONFLICT'
   with zipfile.ZipFile(assembly) as z:
    info=z.infolist();assert z.testzip() is None,'ZIP_CRC_FAILURE'
   dest=RUN/r['filename'];assembly.rename(dest);rec['verified']=True;result['network_charge_bytes']-=1
   result['verified'].append(dict(path=dest.relative_to(ROOT).as_posix(),bytes=r['size'],sha256=r['sha256'],zip_expanded_bytes=sum(i.file_size for i in info),zip_members=len(info),zip_crc_pass=True))
  except Exception as e:
   rec['error']=type(e).__name__+': '+str(e);result['failures']+=1;raise
  finally:
   conn.close();rec['elapsed_seconds']=time.monotonic()-started;rec['retained_assembly_bytes']=assembly.stat().st_size if assembly.exists() else 0;write('DOWNLOAD.json',result)
  print(r['name'],'VERIFIED',flush=True)
 result['status']='ALL_7_ACQUIRED'
except Exception as e:result['status']='STOPPED';result['reason']=type(e).__name__+': '+str(e)
result.update(phase_closed=True,elapsed_seconds=time.monotonic()-began,final_free_bytes=shutil.disk_usage('C:/').free,known_expansion_bytes=170798396+sum(v['zip_expanded_bytes'] for v in result['verified']),complete_wheel_count=15+len(result['verified']),missing_names=[r['name'] for r in rows if r['filename'] not in {Path(v['path']).name for v in result['verified']}])
write('DOWNLOAD.json',result)
write('INVENTORY.json',dict(inherited15=old,new_verified=result['verified'],complete_wheel_count=result['complete_wheel_count'],missing_names=result['missing_names'],known_expansion_bytes=result['known_expansion_bytes'],complete_expansion_known=not result['missing_names'],installation_temporary_upper_bound_bytes=None,installation_attempts=0))
(OUT/'REPORT.md').write_text('# Smol acquisition072\n\nRoot explicitly authorized this independent80MiB/300s stage from original512MiB remaining300532469 B.070 stays closed and unchanged. Read project AGENTS/research skill/science/runtime/project-map/OpsPipeline earlier in same context; scope and rules retained. Root owns shared/provider/Git.\n\n'+f"Status {result['status']}; reason {result.get('reason','none')}. Requests {len(result['attempts'])}; new verified {len(result['verified'])}; total complete {result['complete_wheel_count']}; failures {result['failures']}; body explicitly read and saved {result['body_read_and_saved_bytes']} B; conservative network charge {result['network_charge_bytes']} B. Elapsed {result['elapsed_seconds']:.3f}s.\n\n"+'Actual HTTP implementation uses default verified TLS with TLS1.2 min/max and HTTP1.1, direct public PyPI only; no redirect/retry/credentials. Response headers are validated before any application body read/write. Offline tests use the same gated-copy function and prove200/wrong range/changed or weak ETag/wrong length cause zero read calls and zero body bytes saved. TLS/socket buffering below the application may occur and is not measured; no claim that a rejected server transmits zero wire bytes. Expected body+1 is conservatively charged on failure.\n\n'+'Original partial size/SHA was verified, copied to a new assembly only, and remains immutable. Range requires206, exact Content-Range, original strong ETag and exact suffix Content-Length;200 or identity drift stops without fallback. Full original size/SHA plus ZIP CRC is required before declaring a wheel complete. Other original15 wheels were inventory-reused without repeating their CRC.\n\n'+f"Last space check is in DOWNLOAD.json. Each request used actual Cfree vs3GiB floor +36450000 original temporary reserve +170798396 known expansion +new verified expansions +rounded expected full allocation +262144 evidence headroom. Final free sample {result['final_free_bytes']} B; known expansion now {result['known_expansion_bytes']} B. Remaining: {', '.join(result['missing_names']) or 'none'}.\n\n"+'No installation, extraction, model/native probe, provider/credential mutation, cleanup, Git or shared-handoff edit. Installation needs complete expansion inventory and a justified full staging/temporary upper bound, plus fresh space admission and separate authorization. Known expansion alone is not installation readiness; no student-learning claim. New acquisitions must be reused rather than repeated. Failed URL cannot be retried in this stage.\n\n'+'BUDGET.json charges only072 network plus new source/evidence/runtime disk, per-file4096-byte estimates. All historical charges retained. This payload-based convention does not measure protocol overhead. INPUT_SHA256 binds inherited contract, partial and metadata; final verification confirms inputs unchanged. BACKUP_WHITELIST excludes runtime; DELIVERY_SHA256 also identifies runtime evidence locally. No cloud-backup claim.\n',encoding='utf8')
for n in ('BUDGET.json','BACKUP_WHITELIST.json','DELIVERY_SHA256.json'):write(n,{})
for _ in range(4):
 write('BACKUP_WHITELIST.json',{'files':[p.relative_to(ROOT).as_posix() for p in files() if RUN not in p.parents],'excluded':['all runtime wheels/assemblies/partials','all unchanged prior evidence']})
 write('BUDGET.json',dict(original_limit_bytes=536870912,inherited_remaining_conservative_bytes=300532469,new_stage_cap_bytes=83886080,new_network_charged_upper_bytes=result['network_charge_bytes'],new_body_read_and_saved_bytes=result['body_read_and_saved_bytes'],new_disk_logical_bytes=sum(p.stat().st_size for p in files()),new_disk_cluster_rounded_estimate_bytes=disk(),new_combined_cost_bytes=result['network_charge_bytes']+disk(),remaining_conservative_bytes=300532469-result['network_charge_bytes']-disk(),stage_cap_remaining_bytes=83886080-result['network_charge_bytes']-disk(),http_requests=len(result['attempts']),failures=result['failures'],phase_closed=True,installation_attempts=0,native_probe_attempts=0))
 write('DELIVERY_SHA256.json',{'files':[dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for p in files() if p.name!='DELIVERY_SHA256.json']})
assert read(OUT/'BUDGET.json')['new_disk_cluster_rounded_estimate_bytes']==disk()
assert result['network_charge_bytes']+disk()<=83886080
for v in read(OUT/'INPUT_SHA256.json')['files']:assert sha(ROOT/v['path'])==v['sha256']
print(json.dumps({'status':result['status'],'reason':result.get('reason'),'budget':read(OUT/'BUDGET.json')}),flush=True)
