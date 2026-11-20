"""Finite identical part GET retries; no unverified prefix reaches the TAR parser."""
import hashlib,ssl,time
from pathlib import Path
from urllib.parse import urlsplit
import requests
from research.pusht_dataset192_export_fix_20261023.download import save,safe_trace


def transient(error):
    nodes=[];pending=[error];seen=set()
    while pending:
        value=pending.pop()
        if not isinstance(value,BaseException) or id(value) in seen:continue
        seen.add(id(value));nodes.append(value)
        pending += [value.__cause__,value.__context__,getattr(value,'reason',None)]
        pending += [v for v in value.args if isinstance(v,BaseException)]
    tls=[v for v in nodes if isinstance(v,(requests.exceptions.SSLError,ssl.SSLError))]
    if tls:
        if any('CERTIFICATE_VERIFY_FAILED' in str(v) or 'certificate verify failed' in str(v).lower() for v in tls):return False
        return any('DECRYPTION_FAILED_OR_BAD_RECORD_MAC' in str(v) or isinstance(v,ssl.SSLEOFError) or 'UNEXPECTED_EOF' in str(v) for v in tls)
    return any(isinstance(v,(requests.exceptions.ConnectionError,requests.exceptions.Timeout,
                             requests.exceptions.ChunkedEncodingError)) for v in nodes)


class BufferedResponse:
    status_code=200
    def __init__(self,data):self.data=data;self.headers={'Content-Length':str(len(data)),'Content-Encoding':'identity'}
    def iter_content(self,chunk_size):
        for offset in range(0,len(self.data),chunk_size):yield bytes(self.data[offset:offset+chunk_size])
    def close(self):self.data.clear()


class BufferedPartsAPI:
    def __init__(self,factory,parts,evidence,secret='',sleep=time.sleep):
        self.factory=factory;self.parts={p['file_id']:p for p in parts};self.evidence=Path(evidence)
        self.evidence.mkdir(exist_ok=True);self.secret=secret;self.sleep=sleep
    def __getattr__(self,name):return getattr(self.factory(),name)
    def request(self,method,url,**kwargs):
        u=urlsplit(url);part=self.parts.get(u.path.rsplit('/',1)[-1])
        if method!='GET' or u.scheme!='https' or u.netloc!='www.googleapis.com' or part is None:
            raise ValueError('Exact provider part GET only')
        if not 0<part['bytes']<=64*1024*1024:raise ValueError('Bounded part required')
        for attempt in range(1,4):
            row=dict(index=part['index'],file_id=part['file_id'],expected_bytes=part['bytes'],expected_sha256=part['sha256'],
                     attempt=attempt,max_attempts=3,method='GET',bytes_read=0,http_status=None,phase='REQUEST',
                     started_epoch=time.time(),parser_bytes_released=0,TLS_verify=True,mutation_calls=0)
            response=None;data=bytearray();checksum=hashlib.sha256()
            try:
                response=self.factory().request(method,url,**kwargs);row['http_status']=response.status_code
                if response.status_code!=200:raise ValueError('Full provider part response required')
                if response.headers.get('Content-Encoding','identity')!='identity':raise ValueError('Encoding differs')
                length=response.headers.get('Content-Length')
                if length is not None and int(length)!=part['bytes']:raise ValueError('Part length header differs')
                row['phase']='BODY'
                for block in response.iter_content(1024*1024):
                    if not block:continue
                    if len(data)+len(block)>part['bytes']:raise ValueError('Part exceeds expected length')
                    data.extend(block);checksum.update(block);row['bytes_read']=len(data)
                row['phase']='FULL_SHA'
                if len(data)<part['bytes']:raise requests.exceptions.ChunkedEncodingError('EARLY_EOF_BEFORE_EXPECTED_LENGTH')
                if checksum.hexdigest()!=part['sha256']:raise ValueError('Full part SHA differs')
                row.update(status='VERIFIED_BEFORE_PARSER',completed_epoch=time.time(),actual_sha256=checksum.hexdigest())
                save(self.evidence/f"GET_PART_{part['index']:04d}_ATTEMPT_{attempt}.json",row)
                return BufferedResponse(data)
            except Exception as exc:
                retry=transient(exc) and attempt<3
                row.update(status='FAILED_PREFIX_DISCARDED',retry=retry,completed_epoch=time.time(),**safe_trace(exc,self.secret))
                save(self.evidence/f"GET_PART_{part['index']:04d}_ATTEMPT_{attempt}.json",row)
                data.clear()
                if not retry:raise
                self.sleep(attempt)
            finally:
                if response is not None:response.close()
