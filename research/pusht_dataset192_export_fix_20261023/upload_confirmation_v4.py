"""One PUT, then read-only exact byte reconciliation for a timed-out response."""
from pathlib import Path,PurePosixPath
import hashlib,json,shutil,time
from binding import read,write,sha
from send_diagnostics_v3 import protected_error
from scripts.colab_maintenance_20261021.runtime.capture import protect

def read_timeout(error):
    import requests
    from urllib3.exceptions import ReadTimeoutError
    todo=[error];seen=set()
    while todo:
        item=todo.pop()
        if not isinstance(item,BaseException) or id(item) in seen:continue
        seen.add(id(item))
        if isinstance(item,(requests.exceptions.Timeout,requests.exceptions.ConnectionError,ReadTimeoutError,TimeoutError)):return True
        todo.extend([item.__cause__,item.__context__])
    return False

class UploadUnknown(RuntimeError):pass

class ConfirmingContents:
    def __init__(self,client,*,base,endpoint,notebook_uuid,private):
        self.client=client;self.base=base;self.endpoint=endpoint;self.notebook_uuid=notebook_uuid
        self.private=Path(private);self.private.mkdir(parents=True,exist_ok=False);protect(self.private)
        self.number=0;self.cached=None;self.failed=False
    def __getattr__(self,name):return getattr(self.client,name)
    def upload(self,source,remote):
        if self.failed:raise UploadUnknown('Earlier upload unconfirmed; no further writes')
        if self.cached is not None:raise UploadUnknown('Confirmed readback must be consumed before another upload')
        source=Path(source);path=PurePosixPath(remote)
        if not remote.startswith(self.base+'/') or '..' in path.parts or str(path)!=remote:
            raise ValueError('Only the exact owned bootstrap path may be uploaded')
        self.number+=1;folder=self.private/('upload_'+str(self.number).zfill(3));folder.mkdir();protect(folder)
        expected=sha(source);size=source.stat().st_size
        intent=dict(endpoint=self.endpoint,notebook_uuid=self.notebook_uuid,remote_exact_path=remote,
            local_exact_path=str(source.resolve()),local_sha256=expected,local_bytes=size,method='PUT',
            phase='PUT_ENTERED',timeout_seconds=[10,60],PUT_calls=1,automatic_PUT_replay=False,started_epoch=time.time())
        write(folder/'INTENT.json',intent)
        try:
            result=self.client.upload(str(source),remote)
        except Exception as error:
            proof=protected_error(folder,'PUT_RESPONSE_ERROR',error)
            write(folder/'PUT_RESPONSE_UNKNOWN.json',dict(error=proof,response_returned=False,
                write_applied='UNKNOWN',method='PUT',timeout_seconds=[10,60],epoch=time.time()))
            if not read_timeout(error):
                self.failed=True;raise
            target=folder/'RECONCILED_BYTES.private'
            try:
                # Existing client retains its qualified GET-only bounds. Never
                # retry the mutation or infer absence from an unknown response.
                self.client.download(remote,str(target))
                if target.stat().st_size!=size or sha(target)!=expected or sha(source)!=expected:
                    raise ValueError('Exact remote/source bytes do not match the upload intent')
            except Exception as read_error:
                self.failed=True
                write(folder/'OUTCOME.json',dict(status='UPLOAD_UNKNOWN_NO_REPLAY',write_applied='UNKNOWN',
                    GET_error_type=type(read_error).__name__,remote_exact_path=remote,PUT_calls=1,
                    compute_replayed=False,assignment_replayed=False,epoch=time.time()))
                raise UploadUnknown('Timed-out PUT could not be confirmed; no repeat upload or work') from error
            self.cached=(remote,target,expected,size)
            write(folder/'OUTCOME.json',dict(status='EXACT_BYTES_CONFIRMED_AFTER_PUT_RESPONSE_UNKNOWN',
                remote_exact_path=remote,sha256=expected,bytes=size,PUT_calls=1,
                confirmation='EXISTING_CONTENTS_GET_FULL_BYTE_SHA256',response_returned=False,epoch=time.time()))
            return None
        write(folder/'OUTCOME.json',dict(status='PUT_RETURNED_READBACK_PENDING',response_returned=True,
            remote_exact_path=remote,PUT_calls=1,epoch=time.time()))
        return result
    def download(self,remote,target):
        if self.cached is not None and self.cached[0]==remote:
            _,cached,digest,size=self.cached
            if cached.stat().st_size!=size or sha(cached)!=digest:raise UploadUnknown('Confirmed local readback changed')
            target=Path(target)
            if target.exists():raise FileExistsError('Fresh original readback target required')
            shutil.copyfile(cached,target)
            if target.stat().st_size!=size or sha(target)!=digest:raise UploadUnknown('Readback handoff differs')
            self.cached=None;return
        return self.client.download(remote,str(target))
