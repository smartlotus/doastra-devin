import hashlib,importlib.util,json,sys,tempfile,threading,time,unittest,uuid
from pathlib import Path
from .contents import Contents,digest
ROOT=Path(__file__).resolve().parents[4]
class Memory:
 def __init__(self):self.rows={};self.puts=0;self.fail=False
 def put(self,key,raw):
  self.puts+=1
  if self.fail:raise OSError('uncertain PUT')
  if key in self.rows:raise ValueError('duplicate provider write')
  self.rows[key]=raw;return dict(sha256=digest(raw),bytes=len(raw))
 def get(self,key):
  if key not in self.rows:raise FileNotFoundError(key)
  return self.rows[key]
class Tests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory(dir=Path(__file__).parent);self.addCleanup(self.tmp.cleanup);self.base=Path(self.tmp.name);self.backend=Memory();self.remote='/tmp/b1_owned'
  self.context=dict(task_id='B1-PAIRED-EVAL-20261027',endpoint='LOCAL_PROTOCOL_FIXTURE',notebook_uuid=str(uuid.uuid4()),source_packet_sha256='a'*64)
  self.rid='data_renew_001';self.c=Contents(self.backend,self.base/'host',self.remote,self.context,self.rid)
 def test_event_and_endpoint_isolation(self):
  key=self.c.key(self.remote+'/private/access.json')
  other=Contents(self.backend,self.base/'other',self.remote,dict(self.context,endpoint='other'),self.rid)
  later=Contents(self.backend,self.base/'later',self.remote,self.context,'data_renew_002')
  self.assertNotEqual(key,other.key(self.remote+'/private/access.json'));self.assertNotEqual(key,later.key(self.remote+'/private/access.json'))
 def test_unknown_put_not_replayed_after_restart(self):
  p=self.base/'s';p.write_bytes(b'payload');self.backend.fail=True
  with self.assertRaises(OSError):self.c.upload(p,self.remote+'/T1_OFFER_'+self.rid+'.json')
  other=Contents(self.backend,self.base/'host',self.remote,self.context,self.rid)
  with self.assertRaises(FileExistsError):other.upload(p,self.remote+'/T1_OFFER_'+self.rid+'.json')
  self.assertEqual(self.backend.puts,1)
 def test_completed_put_idempotent_and_changes_refused(self):
  p=self.base/'s';p.write_bytes(b'payload');path=self.remote+'/T1_OFFER_'+self.rid+'.json'
  self.c.upload(p,path);self.c.upload(p,path);self.assertEqual(self.backend.puts,1)
  p.write_bytes(b'changed')
  with self.assertRaises(ValueError):self.c.upload(p,path)
 def test_foreign_paths_rejected(self):
  for path in ('/tmp/foreign/private/access.json',self.remote+'/../x',self.remote+'/master.json',self.remote+'/T1_OFFER_data_renew_002.json'):
   with self.assertRaises(ValueError):self.c.key(path)
 def test_original_worker_offer_active_confirm(self):
  directory=ROOT/'reports/branch1_t1_confirm_r2_qual_20261021'
  previous={n:sys.modules.get(n) for n in ('protocol','boundary','controller_offer')}
  def load(name):
   spec=importlib.util.spec_from_file_location(name,directory/(name+'.py'));m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
  try:
   protocol=load('protocol');boundary=load('boundary');offer=load('controller_offer')
   worker=self.base/'worker';(worker/'private').mkdir(parents=True);host=self.base/'offer';host.mkdir()
   slot=worker/'private/access.json';protocol.immutable(slot,dict(access_token='FIXTURE_OLD',expires_at_epoch=time.time()+100,scopes=sorted(protocol.SCOPES)))
   candidate=self.base/'candidate';protocol.immutable(candidate,dict(access_token='FIXTURE_NEW',expires_at_epoch=time.time()+3600,scopes=sorted(protocol.SCOPES)))
   binding=dict(boundary_protocol=protocol.PROTOCOL,endpoint=self.context['endpoint'],hard_deadline_epoch=time.time()+4000,execution_mode='LOCAL_PROTOCOL_FIXTURE')
   state=dict(opened_root=None,scientific_write_inflight=False,credential_renewals=0);result={}
   class Objects:
    pending=False
    def put(self,path,generation,cap):return dict(tier='LOCAL_FIXTURE_FULL_BYTE_READBACK',sha256=digest(Path(path).read_bytes()),bytes=Path(path).stat().st_size)
   def work():
    try:result['value']=boundary.ensure(worker,state,Objects(),binding,dict(credential_required_validity_seconds=1290,credential_wait_seconds=10),request_id=self.rid)
    except BaseException as exc:result['error']=repr(exc)
   thread=threading.Thread(target=work);thread.start()
   def wait(path):
    deadline=time.monotonic()+8
    while not path.exists():
     if time.monotonic()>deadline:raise TimeoutError(str(path))
     time.sleep(.01)
   try:
    request_path=worker/('T1_REQUEST_'+self.rid+'.json');wait(request_path);request=json.loads(request_path.read_bytes())
    wc=Contents(self.backend,self.base/'worker_journal',self.remote,self.context,self.rid)
    wc.upload(request_path,self.remote+'/'+request_path.name);request_copy=self.base/'host_request';self.c.download(self.remote+'/'+request_path.name,request_copy)
    self.assertEqual(request,json.loads(request_copy.read_bytes()))
    offered=offer.offer(candidate,request,self.c,self.remote,host,binding)
    wc.download(self.remote+'/'+offered['candidate_path'],worker/offered['candidate_path'])
    wc.download(self.remote+'/T1_OFFER_'+self.rid+'.json',worker/('T1_OFFER_'+self.rid+'.json'))
    active=worker/('T1_ACTIVE_'+self.rid+'.json');wait(active)
    wc.upload(slot,self.remote+'/private/access.json');wc.upload(active,self.remote+'/'+active.name)
    local_active=self.base/'active';self.c.download(self.remote+'/'+active.name,local_active)
    offer.confirm(local_active,request,self.c,self.remote,host,binding)
    wc.download(self.remote+'/T1_CONFIRM_'+self.rid+'.json',worker/('T1_CONFIRM_'+self.rid+'.json'))
   finally:
    thread.join(11)
    if thread.is_alive():(worker/'STOP').touch();thread.join(2)
   self.assertFalse(thread.is_alive());self.assertNotIn('error',result);self.assertEqual(result['value']['status'],'ACTIVE_CONFIRMED');self.assertEqual(state['credential_renewals'],1);self.assertEqual(slot.read_bytes(),candidate.read_bytes())
  finally:
   for name,value in previous.items():
    if value is None:sys.modules.pop(name,None)
    else:sys.modules[name]=value
if __name__=='__main__':unittest.main()
