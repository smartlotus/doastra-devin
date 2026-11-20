"""Windows active-slot GET: at most2 attempts,20s each inside one45s deadline.

Only the parent publishes the requested target after the retained child exits.
The child receives a protected request-file path, never credentials in argv.
"""
import argparse,base64,hashlib,json,os,subprocess,sys,time,uuid
from pathlib import Path
from urllib.parse import urlsplit,quote
from binding import ROOT,read,write,sha
sys.path.insert(0,str(ROOT))
from scripts.colab_maintenance_20261021.runtime.capture import protect
from scripts.colab_maintenance_20261021.runtime.windows_guard_v1 import retained_identity

def timeout_error(error):
    import requests
    from urllib3.exceptions import ReadTimeoutError
    todo=[error];seen=set()
    while todo:
        e=todo.pop()
        if not isinstance(e,BaseException) or id(e) in seen:continue
        seen.add(id(e))
        if isinstance(e,(requests.exceptions.ReadTimeout,ReadTimeoutError,TimeoutError)):return True
        todo.extend([e.__cause__,e.__context__,getattr(e,'reason',None)])
        todo.extend(x for x in e.args if isinstance(x,BaseException))
    return False

def child(request_path):
    import requests
    request=read(request_path);folder=Path(request_path).parent;response=None
    try:
        if time.time()>=request['attempt_deadline_epoch']:raise TimeoutError('Attempt expired before HTTP')
        api=requests.Session();api.trust_env=False
        if request['proxy']:api.proxies.update(http=request['proxy'],https=request['proxy'])
        response=api.get(request['url'],params={'authuser':'0','colab-runtime-proxy-token':request['token'],'content':'1'},
                         timeout=(min(5,request['seconds']),request['seconds']),verify=True,stream=True,allow_redirects=False)
        response.raise_for_status()
        if response.status_code!=200:raise ValueError('Exact Contents GET200 required; no redirects')
        size=0
        with (folder/'WIRE.pending').open('xb') as stream:
            for block in response.iter_content(4096):
                if time.time()>=request['attempt_deadline_epoch']:raise TimeoutError('Same attempt deadline reached')
                size+=len(block)
                if size>98304:raise ValueError('Credential Contents envelope exceeds96KiB')
                stream.write(block);stream.flush();os.fsync(stream.fileno())
        value=json.loads((folder/'WIRE.pending').read_bytes())
        if value.get('type')!='file':raise ValueError('Active slot must be a file')
        if value.get('format')=='base64':data=base64.b64decode(value['content'],validate=True)
        elif value.get('format')=='text':data=value['content'].encode('utf8')
        else:raise ValueError('Unsupported Contents file encoding')
        if len(data)>32768:raise ValueError('Credential readback exceeds32KiB')
        if time.time()>=request['attempt_deadline_epoch']:raise TimeoutError('Late result cannot publish')
        with (folder/'DECODED.pending').open('xb') as stream:stream.write(data);stream.flush();os.fsync(stream.fileno())
        write(folder/'RESULT.json',dict(status='READ_COMPLETE',bytes=len(data),sha256=hashlib.sha256(data).hexdigest()))
    except Exception as error:
        write(folder/'RESULT.json',dict(status='READ_TIMEOUT' if timeout_error(error) else 'NON_RETRYABLE_READ_FAILURE',
                                       error_type=type(error).__name__,http_status=getattr(response,'status_code',None)))
    finally:
        if response is not None:response.close()

class ActiveSlotReadback:
    def __init__(self,transport,*,active_slot,deadline,owned_session,endpoint,evidence_dir,qualification_only=False,_test_bounds=None):
        if sys.platform!='win32':raise RuntimeError('Windows-only retained-process reader')
        if owned_session.endpoint!=endpoint or not endpoint:raise ValueError('Exact owned endpoint/session required')
        origin=owned_session.url.rstrip('/');parsed=urlsplit(origin)
        local=parsed.hostname in ('127.0.0.1','localhost','::1')
        if parsed.username or parsed.password or parsed.query or parsed.fragment:raise ValueError('Canonical owned origin required')
        if qualification_only:
            if not local or parsed.scheme!='http':raise ValueError('Qualification is localhost HTTP only')
        elif parsed.scheme!='https':raise ValueError('Production owned runtime must use HTTPS')
        if _test_bounds is not None and not qualification_only:raise ValueError('Production timing cannot be overridden')
        self.attempt_seconds,self.total_seconds=_test_bounds or (20.,45.)
        if not 0<self.attempt_seconds<=20 or not self.attempt_seconds<=self.total_seconds<=45:raise ValueError('Only narrower fixture timing accepted')
        self.transport=transport;self.active_slot=active_slot;self.deadline=float(deadline);self.events=[]
        self.origin=origin;self.token=owned_session.token;self.endpoint=endpoint
        self.folder=Path(evidence_dir).resolve();self.folder.relative_to(ROOT);self.folder.mkdir(parents=True,exist_ok=True);protect(self.folder)
        from transport import route
        self.proxy=None if qualification_only else route()
    def upload(self,source,remote):return self.transport.upload(source,remote)
    def download(self,remote,target):
        if remote!=self.active_slot:return self.transport.download(remote,target)
        target=Path(target).resolve();target.relative_to(ROOT)
        if target.exists():raise FileExistsError('Prior target cannot be blindly reused')
        target.parent.mkdir(parents=True,exist_ok=True);protect(target.parent)
        end_epoch=min(self.deadline,time.time()+self.total_seconds)
        end=time.monotonic()+max(0,end_epoch-time.time())
        for number in (1,2):
            if min(end-time.monotonic(),end_epoch-time.time())<self.attempt_seconds:
                raise TimeoutError('Insufficient remaining same deadline for a complete read attempt')
            folder=self.folder/('read_'+str(number)+'_'+uuid.uuid4().hex);folder.mkdir();protect(folder)
            started=time.time();operation_end=min(end,time.monotonic()+self.attempt_seconds)
            request=dict(url=self.origin+'/api/contents/'+quote(remote.strip('/'),safe='/'),token=self.token,
                         proxy=self.proxy,seconds=self.attempt_seconds,attempt_deadline_epoch=min(end_epoch,started+self.attempt_seconds))
            write(folder/'REQUEST_PRIVATE.json',request)
            write(folder/'READ_STARTED.json',dict(attempt=number,started_epoch=started,total_deadline_epoch=end_epoch,
                  attempt_deadline_epoch=request['attempt_deadline_epoch'],operation='ACTIVE_SLOT_GET_ONLY'))
            timed_out=False
            with (folder/'CHILD_PRIVATE.log').open('xb') as log:
                process=subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve()),'--request',str(folder/'REQUEST_PRIVATE.json')],
                    cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,close_fds=True,
                    creationflags=subprocess.CREATE_NO_WINDOW|subprocess.CREATE_NEW_PROCESS_GROUP)
                owner=retained_identity(process)
                try:code=process.wait(timeout=max(0,operation_end-time.monotonic()))
                except subprocess.TimeoutExpired:
                    timed_out=True
                    if retained_identity(process)!=owner:raise RuntimeError('Retained child identity mismatch; no retry or publish')
                    process.terminate();code=process.wait(timeout=5)
            # No child is alive after this point; it never knew the target path.
            result=read(folder/'RESULT.json') if (folder/'RESULT.json').exists() else {'status':'CHILD_EXIT_WITHOUT_RESULT'}
            if timed_out:result={'status':'READ_TIMEOUT','error_type':'RetainedProcessDeadline'}
            partial={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in (folder/'WIRE.pending',folder/'DECODED.pending') if p.exists()}
            event=dict(attempt=number,status=result['status'],child=owner,process_exit_code=code,
                       child_exited=True,finished_epoch=time.time(),elapsed_seconds=time.time()-started,partial_private_bytes=partial)
            self.events.append(event);write(folder/'READ_FINISHED.json',event)
            if result['status']=='READ_COMPLETE':
                if code!=0 or time.monotonic()>operation_end or time.time()>end_epoch:raise TimeoutError('Late closed result refused')
                path=folder/'DECODED.pending'
                if path.stat().st_size!=result['bytes'] or sha(path)!=result['sha256']:raise ValueError('Closed decoded bytes differ')
                os.replace(path,target);return
            if result['status']!='READ_TIMEOUT':raise RuntimeError('Nonretryable active-slot GET failure: '+result['status'])
            if number==2:raise TimeoutError('Both active-slot attempts timed out under the same deadline')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--request',required=True);a=p.parse_args();child(a.request)
