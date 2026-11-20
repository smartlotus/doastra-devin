"""Exact monitor9 read-only recovery: 1MiB, at most3 GETs per offset,180s total."""
from pathlib import Path
import datetime,hashlib,json,os,sys,time,traceback
import requests
from publish_assets import prepare,load_json
from publish_assets_windows_v2 import native_lock,native_save
from windows_tls_route_v1 import make_session
ROOT=Path(__file__).resolve().parents[3]
R=ROOT/'reports/colab_maintenance_20261021/storage'
P=R/'.private/b1_monitor9_source_2e85514a'
F='1-GHPljcvdjLEALLNVrPa0Ol-TGMDjI9W'
J=P/'uploads/b1-b1-historical-monitor9-2e85514a7c4d.json'
OUT=R/'B1_MONITOR9_RANGE1M_RECOVERY_195.json'

def save(path,value):
    with path.open('x',encoding='utf8') as stream:
        json.dump(value,stream,indent=2);stream.write('\n');stream.flush();os.fsync(stream.fileno())

def main():
    if OUT.exists():raise FileExistsError('Recovery already closed; no replay')
    cache=P/'provider_range1m_recovery_195';cache.mkdir()
    sys.path.insert(0,str(ROOT/'scripts/colab_maintenance_20261021/runtime'))
    from capture import protect
    protect(cache)
    save(cache/'INTENT.json',dict(epoch=time.time(),file_id=F,range_bytes=1048576,max_attempts_per_offset=3,total_seconds=180))
    req=load_json(R/'B1_MONITOR9_PUBLISH_REQUEST_189.json');tr,ns,source=prepare(req)
    deadline=time.monotonic()+180
    result=dict(status='NOT_ADMISSIBLE',observed_epoch=time.time(),file_id=F,range_bytes=1048576,max_attempts_per_offset=3,total_budget_seconds=180,prior4MiB_provider_bytes_retained=False,prefix_re_read_for_whole_SHA=True,prior_version_id_not_retained=True,provider_writes=0,OAuth_POSTs=0,VM_calls=0,GETs=0,ranges=[],attempts=[],next_unverified_offset=0)
    class Auth:
        def bearer(self,force=False):
            if force:raise RuntimeError('No refresh')
            d=load_json(ROOT/'.runtime/drive_transport_20261021/private/token.json')
            if datetime.datetime.fromisoformat(d['expiry'].replace('Z','+00:00')).timestamp()<time.time()+60:raise RuntimeError('Cached grant insufficient; no refresh')
            return d['token'],None
    def request(**kwargs):
        remaining=deadline-time.monotonic()
        if remaining<2:raise TimeoutError('Original180s budget exhausted')
        session=make_session(route_mode='DIRECT',connect_seconds=min(10,remaining),read_seconds=min(30,remaining))
        api=tr.DriveAPI(Auth(),session=session);result['GETs']+=1
        try:return session,api.request('GET',tr.API+'files/'+F,**kwargs)
        except BaseException:session.close();raise
    def metadata():
        session,response=request(expected=(200,),params={'fields':'id,size,md5Checksum,sha256Checksum,parents,version,modifiedTime,headRevisionId,appProperties'})
        try:
            value=response.json();value['_ETag']=response.headers.get('ETag');return value
        finally:response.close();session.close()
    try:
        with native_lock(J.with_suffix('.lock')):
            state=load_json(J);assert state['file_id']==F and state['sha256']==req['asset']['sha256']
            baseline=metadata()
            assert int(baseline['size'])==state['bytes'] and baseline['md5Checksum']==state['md5'] and state['parent'] in baseline['parents']
            result['metadata_before']=baseline;save(cache/'METADATA_BEFORE.json',baseline)
            digest=hashlib.sha256();total=state['bytes']
            for start in range(0,total,1048576):
                end=min(start+1048576,total)-1;complete=False
                for attempt in range(1,4):
                    if time.monotonic()>=deadline:raise TimeoutError('Original180s budget exhausted')
                    session=response=None;part=cache/(str(start)+'.attempt'+str(attempt)+'.partial')
                    rec=dict(start=start,end=end,attempt=attempt,observed_epoch=time.time())
                    try:
                        headers={'Range':f'bytes={start}-{end}','Cache-Control':'no-cache'}
                        if baseline.get('_ETag'):headers['If-Match']=baseline['_ETag']
                        session,response=request(expected=(206,),params={'alt':'media'},headers=headers,stream=True)
                        if response.headers.get('Content-Range')!=f'bytes {start}-{end}/{total}':raise ValueError('Content-Range mismatch')
                        count=0;piece=hashlib.sha256()
                        with part.open('xb') as stream:
                            for block in response.iter_content(65536):
                                if time.monotonic()>=deadline:raise TimeoutError('Original180s budget exhausted')
                                count+=len(block)
                                if count>end-start+1:raise ValueError('Range exceeds exact length')
                                stream.write(block);piece.update(block)
                            stream.flush();os.fsync(stream.fileno())
                        if count!=end-start+1:raise ValueError('Range incomplete')
                        raw=part.read_bytes()
                        if hashlib.sha256(raw).hexdigest()!=piece.hexdigest():raise ValueError('Provider cache readback mismatch')
                        full=cache/(str(start)+'.bin');os.replace(part,full)
                        digest.update(raw)
                        rec.update(status='PASS',bytes=count,sha256=piece.hexdigest(),HTTP_status=206,provider_cache_path=full.relative_to(ROOT).as_posix())
                        result['ranges'].append(dict(rec));result['next_unverified_offset']=end+1;complete=True
                    except Exception as error:
                        rec.update(status='FAILED',error_type=type(error).__name__)
                        raw=traceback.format_exc().encode();ep=cache/(str(start)+'.attempt'+str(attempt)+'.error.txt');ep.write_bytes(raw);rec['private_error_sha256']=hashlib.sha256(raw).hexdigest()
                        if part.exists():rec['retained_partial_bytes']=part.stat().st_size
                        if isinstance(error,(ValueError,AssertionError)) or attempt==3 or time.monotonic()>=deadline:raise
                    finally:
                        if response is not None:response.close()
                        if session is not None:session.close()
                        result['attempts'].append(rec);save(cache/(str(start)+'.attempt'+str(attempt)+'.json'),rec)
                    if complete:break
                if not complete:raise RuntimeError('Current offset failed; no other offsets attempted')
            if digest.hexdigest()!=state['sha256']:raise ValueError('Full provider ordered SHA differs')
            result['full_provider_sha256']=digest.hexdigest()
            after=metadata();result['metadata_after']=after
            for key in ('id','size','md5Checksum','parents','version','modifiedTime','headRevisionId','_ETag'):
                if after.get(key)!=baseline.get(key):raise ValueError('Object identity/version changed')
            receipt=dict(file_id=F,parent_id=state['parent'],line=state['line'],generation=state['generation'],bytes=total,sha256=digest.hexdigest(),tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK',committed_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
            state.update(status='COMMITTED',receipt=receipt);native_save(J,state)
            result.update(status='SOURCE_ASSET_PROVIDER_FULL_SHA_COMMITTED',provider_receipt=receipt,all_provider_cache_files_retained=True)
    except Exception as error:result.update(error_type=type(error).__name__,stop_reason='Current failed offset or original deadline; no other failed ranges polled')
    save(OUT,result);print(json.dumps({k:v for k,v in result.items() if k not in ('attempts','ranges')}))
    return 0 if result['status']=='SOURCE_ASSET_PROVIDER_FULL_SHA_COMMITTED' else 1
if __name__=='__main__':raise SystemExit(main())
