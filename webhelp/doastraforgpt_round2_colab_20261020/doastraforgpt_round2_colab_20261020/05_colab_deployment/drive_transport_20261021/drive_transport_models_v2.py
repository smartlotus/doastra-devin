"""Project-local persistent OAuth and immutable Drive API transport.

Uses the existing WSL google-auth/oauthlib/requests installation. Never mounts
Drive, allocates a VM, opens a browser, or changes old Colab credentials.
"""
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit
import argparse
import hashlib
import json
import os
import re
import signal
import sys
import time
import uuid

SCOPES = ['https://www.googleapis.com/auth/drive.readonly',
          'https://www.googleapis.com/auth/drive.file']
ROOT = next((p for p in Path(__file__).resolve().parents if (p/'.git').exists()), Path.cwd())
PRIVATE = ROOT/'.runtime/drive_transport_20261021/private'
LINES = {'mainline', 'b1', 'b2', 'can', 'smolvla', 'pi0', 'act_time', 'mx01'}
API = 'https://www.googleapis.com/drive/v3/'
FIELDS = 'id,name,size,md5Checksum,sha256Checksum,appProperties,parents,mimeType'
CHUNK = 8*1024*1024


class TransportError(RuntimeError):
    pass


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name('.'+path.name+'.'+uuid.uuid4().hex)
    fd = os.open(temporary, os.O_WRONLY|os.O_CREAT|os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, 'w', encoding='utf8') as stream:
            json.dump(value, stream, indent=2)
            stream.write('\n')
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def lock(path):
    import fcntl
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open('a') as stream:
        os.chmod(path, 0o600)
        fcntl.flock(stream, fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def digest(path):
    sha, md5, size = hashlib.sha256(), hashlib.md5(), 0
    with Path(path).open('rb') as stream:
        while block := stream.read(CHUNK):
            sha.update(block); md5.update(block); size += len(block)
    return dict(sha256=sha.hexdigest(), md5=md5.hexdigest(), bytes=size)


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,160}', value):
        raise TransportError('Invalid bounded identifier')
    return value


class LocalAuth:
    def __init__(self, private=PRIVATE):
        self.private = Path(private)

    def login(self, client_json, consent_mode):
        from google_auth_oauthlib.flow import InstalledAppFlow
        client = read(client_json)
        if 'installed' not in client:
            raise TransportError('Desktop installed-app JSON required')
        if self.private.joinpath('token.json').exists():
            raise TransportError('Login already exists; use status/refresh, no repeated consent')
        with lock(self.private/'auth.lock'):
            flow = InstalledAppFlow.from_client_config(client, SCOPES, autogenerate_code_verifier=True)
            credentials = flow.run_local_server(host='127.0.0.1', port=0,
                open_browser=False, timeout_seconds=300,
                authorization_prompt_message='Copy this real Google login URL into your browser:\n{url}',
                success_message='Drive CLI consent completed. You may close this page.',
                access_type='offline', prompt='consent')
            granted = flow.oauth2session.token.get('scope', [])
            if isinstance(granted, str): granted = granted.split()
            if not set(SCOPES) <= set(granted) or not credentials.refresh_token:
                raise TransportError('Required scopes or refresh credential not granted; not saved')
            save(self.private/'token.json', json.loads(credentials.to_json()))
            save(self.private/'login.json', dict(consent_mode_declared=consent_mode,
                console_mode_verified=False, scopes=list(granted),
                logged_in_at_utc=datetime.now(timezone.utc).isoformat(),
                testing_refresh_expiry_warning=consent_mode=='testing'))
        return {'status':'LOCAL_LOGIN_SAVED', 'consent_mode_declared':consent_mode,
                'long_term_access_verified':False, 'provider_storage_verified':False}

    def bearer(self, force=False):
        from google.oauth2.credentials import Credentials
        from google.auth.transport.requests import Request
        with lock(self.private/'auth.lock'):
            path = self.private/'token.json'
            if not path.exists(): raise TransportError('FIRST_LOGIN_REQUIRED')
            credentials = Credentials.from_authorized_user_info(read(path))
            if not set(SCOPES) <= set(credentials.scopes or []):
                raise TransportError('Stored scopes differ; explicit consent revision required')
            if force or not credentials.valid:
                credentials.refresh(Request())
                save(path, json.loads(credentials.to_json()))
            return credentials.token, credentials.expiry


class ShortAuth:
    """VM access credentials contain no refresh token or client secret."""
    def __init__(self, path): self.path = Path(path)
    def bearer(self, force=False):
        value = read(self.path)
        if set(value) != {'access_token','expires_at_epoch','scopes'}:
            raise TransportError('Expected short credential only; no master secrets on VM')
        if force or value['expires_at_epoch'] <= time.time()+60:
            raise TransportError('SHORT_TOKEN_RENEWAL_REQUIRED_BY_LOCAL_CONTROLLER')
        if not set(SCOPES) <= set(value['scopes']):
            raise TransportError('Short credential scope mismatch')
        return value['access_token'], None


class DriveAPI:
    def __init__(self, auth, session=None):
        if session is None:
            import requests
            session = requests.Session()
        self.auth, self.session = auth, session

    def request(self, method, url, expected=(200,), **kwargs):
        parsed = urlsplit(url)
        if (parsed.scheme!='https' or parsed.hostname!='www.googleapis.com'
                or parsed.username or parsed.password or parsed.fragment):
            raise TransportError('Untrusted provider origin')
        token, _ = self.auth.bearer()
        headers = dict(kwargs.pop('headers', {}), Authorization='Bearer '+token)
        try:
            result = self.session.request(method, url, headers=headers,
                timeout=(10,30), allow_redirects=False, **kwargs)
        except Exception:
            # Never print raw requests exceptions: their URL can contain upload_id.
            raise TransportError('PROVIDER_IO_UNKNOWN_RECONCILE_NO_AUTOMATIC_WRITE_RETRY') from None
        if result.status_code not in expected:
            status = result.status_code
            result.close()
            raise TransportError('PROVIDER_HTTP_'+str(status))
        return result

    def metadata(self, file_id):
        response = self.request('GET', API+'files/'+identifier(file_id), params={'fields':FIELDS})
        try: return response.json()
        finally: response.close()

    def new_id(self):
        response = self.request('GET', API+'files/generateIds', params={'count':1,'space':'drive'})
        try: return identifier(response.json()['ids'][0])
        finally: response.close()

    def resolve_path(self, drive_path, expected_sha, expected_bytes):
        parts=drive_path.split('/')
        if parts[0]!='MyDrive' or len(parts)<2 or any(p in ('','..','.') for p in parts):
            raise TransportError('Exact MyDrive path required; no traversal/empty components')
        parent='root'
        for index,name in enumerate(parts[1:],1):
            escaped=name.replace('\\','\\\\').replace("'","\\'")
            response=self.request('GET',API+'files',params={
                'q':f"'{parent}' in parents and name = '{escaped}' and trashed = false",
                'fields':'nextPageToken,files('+FIELDS+')','pageSize':1000,'spaces':'drive'})
            try:page=response.json()
            finally:response.close()
            rows=page.get('files',[])
            if page.get('nextPageToken') or len(rows)!=1:
                raise TransportError('Drive path missing, duplicated or truncated; no guessed file ID')
            meta=rows[0];parent=identifier(meta['id'])
            if index<len(parts)-1 and meta.get('mimeType')!='application/vnd.google-apps.folder':
                raise TransportError('Intermediate path component is not a folder')
        if int(meta.get('size',-1))!=expected_bytes:
            raise TransportError('Resolved size differs from frozen input')
        if meta.get('sha256Checksum') and meta['sha256Checksum']!=expected_sha:
            raise TransportError('Resolved provider SHA256 differs from frozen input')
        return dict(file_id=parent,drive_path=drive_path,bytes=expected_bytes,sha256=expected_sha,
                    tier='UNIQUE_PATH_METADATA_BINDING_NOT_CONTENT_READBACK',
                    metadata=meta,content_verification_required=True)

    def verify_bytes(self, file_id, expected_sha, max_bytes, output=None):
        response = self.request('GET', API+'files/'+identifier(file_id),
            params={'alt':'media'}, headers={'Cache-Control':'no-cache'}, stream=True)
        checksum, count = hashlib.sha256(), 0
        try:
            for block in response.iter_content(CHUNK):
                count += len(block)
                if count > max_bytes: raise TransportError('Provider byte limit exceeded')
                checksum.update(block)
                if output is not None: output.write(block)
        finally:
            response.close()
        if checksum.hexdigest()!=expected_sha:
            raise TransportError('Provider SHA256 mismatch; no COMMITTED receipt')
        return count


class Store:
    def __init__(self, api, private=PRIVATE):
        self.api, self.private = api, Path(private)

    def namespace(self, line):
        if line not in LINES: raise TransportError('Unknown line')
        state_path = self.private/'namespaces.json'
        with lock(self.private/'namespaces.lock'):
            state = read(state_path) if state_path.exists() else {}
            if line in state:
                record = state[line]
                meta = self.api.metadata(record['id'])
                if meta.get('appProperties',{}).get('doastra_line')!=line:
                    raise TransportError('Namespace identity mismatch')
                if record['status']!='READY':
                    record['status']='READY'; save(state_path,state)
                return record['id']
            if isinstance(getattr(self.api,'auth',None),ShortAuth):
                raise TransportError('VM_NAMESPACE_MAPPING_REQUIRED; cannot create another line folder')
            file_id = self.api.new_id()
            state[line]={'id':file_id,'status':'CREATE_REQUESTED'}
            save(state_path,state)
            # Stable generated ID is retained even if this one POST is ambiguous.
            response = self.api.request('POST', API+'files', expected=(200,201),
                json={'id':file_id,'name':'doastra-cli-'+line+'-20261021',
                      'mimeType':'application/vnd.google-apps.folder',
                      'appProperties':{'doastra_line':line}}, params={'fields':FIELDS})
            response.close()
            if self.api.metadata(file_id).get('appProperties',{}).get('doastra_line')!=line:
                raise TransportError('New namespace readback failed')
            state[line]['status']='READY'; save(state_path,state)
            return file_id

    def bind_namespace(self,manifest,expected_line):
        if (manifest.get('schema')!='doastra.drive.namespace.v1' or manifest.get('line') not in LINES
                or manifest['line']!=expected_line or manifest.get('app_property_key')!='doastra_line'
                or manifest.get('app_property_value')!=expected_line):
            raise TransportError('Invalid namespace manifest or line')
        folder=identifier(manifest['parent_id']);meta=self.api.metadata(folder)
        if (meta.get('mimeType')!='application/vnd.google-apps.folder'
                or meta.get('appProperties',{}).get('doastra_line')!=expected_line):
            raise TransportError('Provider folder does not match namespace manifest')
        with lock(self.private/'namespaces.lock'):
            path=self.private/'namespaces.json';state=read(path) if path.exists() else {}
            old=state.get(expected_line)
            if old and old['id']!=folder:raise TransportError('Existing namespace ID cannot be rebound')
            state[expected_line]={'id':folder,'status':'READY'};save(path,state)
        return dict(status='EXISTING_NAMESPACE_BOUND_NO_FOLDER_CREATE',line=expected_line,parent_id=folder)

    def put(self, source, line, generation, expected_sha, max_bytes):
        identifier(generation)
        if line not in LINES: raise TransportError('Unknown line')
        source = Path(source)
        snapshot = digest(source)
        if snapshot['bytes']<1 or snapshot['bytes']>max_bytes or snapshot['sha256']!=expected_sha:
            raise TransportError('Source size/hash differs from frozen transfer')
        journal_path = self.private/'uploads'/(line+'-'+generation+'.json')
        with lock(journal_path.with_suffix('.lock')):
            folder = self.namespace(line)
            if journal_path.exists():
                state = read(journal_path)
                if any(state.get(k)!=v for k,v in dict(snapshot,line=line,generation=generation,parent=folder).items()):
                    raise TransportError('Immutable generation input changed')
                if state['status']=='COMMITTED':
                    count=self.api.verify_bytes(state['file_id'],expected_sha,snapshot['bytes'])
                    if count!=snapshot['bytes']:raise TransportError('Committed provider length changed')
                    return state['receipt']
                if not state.get('upload_url'):
                    raise TransportError('UPLOAD_INIT_UNKNOWN_RECONCILE_STABLE_FILE_ID')
                response = self.api.request('PUT',state['upload_url'],expected=(200,201,308),
                    headers={'Content-Length':'0','Content-Range':'bytes */'+str(snapshot['bytes'])},data=b'')
            else:
                state = dict(snapshot,line=line,generation=generation,parent=folder,
                    file_id=self.api.new_id(),status='SESSION_REQUESTED',offset=0)
                save(journal_path,state)
                response = self.api.request('POST','https://www.googleapis.com/upload/drive/v3/files',
                    expected=(200,201),params={'uploadType':'resumable','fields':FIELDS},
                    headers={'X-Upload-Content-Length':str(snapshot['bytes']),
                             'X-Upload-Content-Type':'application/octet-stream'},
                    json={'id':state['file_id'],'name':generation+'-'+expected_sha,
                          'parents':[folder], 'appProperties':{'doastra_line':line,'sha256':expected_sha}})
                state['upload_url']=response.headers.get('Location')
                response.close()
                url = urlsplit(state['upload_url'] or '')
                if url.scheme!='https' or url.hostname!='www.googleapis.com' or not url.path.startswith('/upload/drive/'):
                    raise TransportError('Invalid resumable session; preserve ID, no retry')
                state['status']='SESSION_OPEN'; save(journal_path,state)
                response = None
            with source.open('rb') as stream:
                while True:
                    if response is not None:
                        code = response.status_code
                        if code in (200,201):
                            response.close(); break
                        confirmed = response.headers.get('Range','')
                        response.close()
                        if confirmed and not re.fullmatch(r'bytes=0-\d+', confirmed):
                            raise TransportError('Invalid resumable acknowledgement')
                        previous_offset=state['offset']
                        state['offset']=int(confirmed.split('-')[1])+1 if confirmed else 0
                        if not 0<=state['offset']<snapshot['bytes']:
                            raise TransportError('Invalid resumable offset')
                        if state['status']=='CHUNK_IN_FLIGHT' and state['offset']<=previous_offset:
                            raise TransportError('Upload made no progress; reconcile, do not loop writes')
                        state['status']='SESSION_OPEN'; save(journal_path,state)
                    offset = state['offset']
                    stream.seek(offset); block=stream.read(min(CHUNK,snapshot['bytes']-offset))
                    if not block: raise TransportError('Source truncated during upload')
                    state['status']='CHUNK_IN_FLIGHT'; save(journal_path,state)
                    response = self.api.request('PUT',state['upload_url'],expected=(200,201,308),
                        headers={'Content-Length':str(len(block)),
                                 'Content-Range':f'bytes {offset}-{offset+len(block)-1}/{snapshot["bytes"]}'},data=block)
            meta = self.api.metadata(state['file_id'])
            if (int(meta.get('size',-1))!=snapshot['bytes'] or meta.get('md5Checksum')!=snapshot['md5']
                    or folder not in meta.get('parents',[]) or meta.get('appProperties',{}).get('sha256')!=expected_sha):
                raise TransportError('Provider metadata mismatch; not committed')
            count = self.api.verify_bytes(state['file_id'],expected_sha,snapshot['bytes'])
            if count!=snapshot['bytes'] or digest(source)!=snapshot:
                raise TransportError('Source changed or provider length mismatch')
            receipt = dict(file_id=state['file_id'],parent_id=folder,line=line,generation=generation,
                bytes=count,sha256=expected_sha,tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK',
                committed_at_utc=datetime.now(timezone.utc).isoformat())
            state.update(status='COMMITTED',receipt=receipt); save(journal_path,state)
            return receipt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--max-seconds',type=int,default=300)
    parser.add_argument('--short-token',type=Path)
    subs=parser.add_subparsers(dest='command',required=True)
    login=subs.add_parser('login');login.add_argument('--client-json',type=Path,required=True)
    login.add_argument('--consent-mode',choices=['testing','production','internal'],required=True)
    status=subs.add_parser('status');status.add_argument('--refresh',action='store_true')
    export=subs.add_parser('export-token');export.add_argument('--line',choices=sorted(LINES),required=True)
    export.add_argument('--min-valid-seconds',type=int,default=300)
    namespace=subs.add_parser('namespace');namespace.add_argument('--line',choices=sorted(LINES),required=True)
    export_ns=subs.add_parser('export-namespace');export_ns.add_argument('--line',choices=sorted(LINES),required=True)
    export_ns.add_argument('--output',type=Path,required=True)
    import_ns=subs.add_parser('import-namespace');import_ns.add_argument('--manifest',type=Path,required=True)
    import_ns.add_argument('--sha256',required=True);import_ns.add_argument('--line',choices=sorted(LINES),required=True)
    resolve=subs.add_parser('resolve');resolve.add_argument('--drive-path',required=True)
    resolve.add_argument('--sha256',required=True);resolve.add_argument('--expected-bytes',type=int,required=True)
    put=subs.add_parser('put');put.add_argument('--source',type=Path,required=True)
    put.add_argument('--line',choices=sorted(LINES),required=True);put.add_argument('--generation',required=True)
    put.add_argument('--sha256',required=True);put.add_argument('--max-bytes',type=int,required=True)
    get=subs.add_parser('get');get.add_argument('--file-id',required=True);get.add_argument('--sha256',required=True)
    get.add_argument('--output',type=Path,required=True);get.add_argument('--max-bytes',type=int,required=True)
    args=parser.parse_args()
    if sys.platform!='linux': raise TransportError('Use the project Ubuntu WSL entry')
    if not 1<=args.max_seconds<=3600: raise TransportError('Finite1..3600second command bound required')
    def deadline(*unused): raise TransportError('COMMAND_DEADLINE_RECONCILE_ANY_IN_FLIGHT_WRITE')
    signal.signal(signal.SIGALRM,deadline); signal.setitimer(signal.ITIMER_REAL,args.max_seconds)
    os.umask(0o077)
    auth=ShortAuth(args.short_token) if args.short_token else LocalAuth()
    if not args.short_token and not (ROOT/'.git').exists():
        raise TransportError('Master login/refresh is local-project only; VM requires short-token')
    if args.command=='login':
        if args.short_token: raise TransportError('No cloud/short-token login')
        result=auth.login(args.client_json,args.consent_mode)
    else:
        api=DriveAPI(auth);store=Store(api)
        if args.command=='status':
            auth.bearer(force=args.refresh)
            response=api.request('GET',API+'about',params={'fields':'storageQuota'})
            try: quota=response.json().get('storageQuota',{})
            finally:response.close()
            result=dict(status='DRIVE_API_ACCESS_OK',quota=quota,provider_write_verified=False,
                        login=read(PRIVATE/'login.json') if not args.short_token else 'SHORT_CREDENTIAL_ONLY')
        elif args.command=='export-token':
            if args.short_token: raise TransportError('Only local master can issue short credentials')
            if not 120<=args.min_valid_seconds<=3500:raise TransportError('Short credential minimum must be120..3500seconds')
            token, expiry=auth.bearer()
            if expiry is None:raise TransportError('Actual token expiry unavailable')
            expiry_epoch=expiry.replace(tzinfo=timezone.utc).timestamp() if expiry.tzinfo is None else expiry.timestamp()
            if expiry_epoch<=time.time()+args.min_valid_seconds:token,expiry=auth.bearer(force=True);expiry_epoch=expiry.replace(tzinfo=timezone.utc).timestamp() if expiry.tzinfo is None else expiry.timestamp()
            expiry_epoch=min(expiry_epoch,time.time()+3600)
            if expiry_epoch<=time.time()+args.min_valid_seconds:raise TransportError('Actual token lifetime cannot cover requested bounded lease')
            path=PRIVATE/'short'/('access-'+args.line+'.json')
            save(path,dict(access_token=token,expires_at_epoch=expiry_epoch,scopes=SCOPES))
            result=dict(status='SHORT_CREDENTIAL_FILE_SAVED',private_path=str(path),line=args.line,
                        expires_at_epoch=expiry_epoch,contains_refresh_token=False,namespace_enforced_by_client_not_Google_scope=True)
        elif args.command=='resolve':result=api.resolve_path(args.drive_path,args.sha256,args.expected_bytes)
        elif args.command=='export-namespace':
            if args.short_token:raise TransportError('Namespace export originates from local mapping')
            folder=store.namespace(args.line)
            manifest=dict(schema='doastra.drive.namespace.v1',line=args.line,parent_id=folder,
                          app_property_key='doastra_line',app_property_value=args.line)
            output=args.output.resolve();output.relative_to(ROOT.resolve())
            if output.exists():raise TransportError('Immutable namespace manifest already exists')
            with output.open('x',encoding='utf8') as stream:json.dump(manifest,stream,indent=2)
            result=dict(status='NAMESPACE_MAPPING_EXPORTED',manifest_sha256=digest(output)['sha256'],**manifest)
        elif args.command=='import-namespace':
            if digest(args.manifest)['sha256']!=args.sha256:raise TransportError('Namespace manifest hash mismatch')
            manifest=read(args.manifest)
            result=store.bind_namespace(manifest,args.line)
        elif args.command=='namespace': result=dict(line=args.line,parent_id=store.namespace(args.line))
        elif args.command=='put': result=store.put(args.source,args.line,args.generation,args.sha256,args.max_bytes)
        else:
            output=args.output.resolve();output.relative_to(ROOT.resolve())
            if args.max_bytes<1 or (not args.short_token and args.max_bytes>256*1024*1024):
                raise TransportError('Local download limited to256MiB; large restores belong on VM')
            if output.exists():raise TransportError('Download refuses existing destination')
            temporary=output.with_name('.'+output.name+'.'+uuid.uuid4().hex+'.pending')
            with temporary.open('xb') as stream:
                count=api.verify_bytes(args.file_id,args.sha256,args.max_bytes,stream)
                stream.flush();os.fsync(stream.fileno())
            os.link(temporary,output)  # Exclusive publication; never overwrite a concurrent writer.
            temporary.unlink()
            result=dict(status='DOWNLOADED_PROVIDER_SHA256_VERIFIED',bytes=count,sha256=args.sha256)
    print(json.dumps(result,ensure_ascii=True))


if __name__=='__main__':
    try:main()
    except KeyboardInterrupt: print('{"status":"INTERRUPTED_RECONCILE"}');sys.exit(130)
    except Exception as error:
        message=str(error) if type(error) is TransportError else type(error).__name__
        print(json.dumps({'status':'NOT_COMPLETED','reason':message}));sys.exit(1)
