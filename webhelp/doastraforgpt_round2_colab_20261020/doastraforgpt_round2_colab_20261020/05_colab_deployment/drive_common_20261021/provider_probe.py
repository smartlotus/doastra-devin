"""Bounded Drive API probe using ALREADY granted drive.file; no VM or OAuth UI.

Run with installed project WSL CLI Python. Credentials stay in memory and their
existing private source; no scopes are requested/expanded or copied to a VM.
Only exact project object names are queried. One <=4KiB immutable probe write is
allowed per contract and guarded by an exclusive marker before the API request.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = next(p for p in BASE.parents if (p/'.git').exists())
PRIVATE = BASE.parent/'.runtime_cli/private/drive_api_20261021'
DRIVE_SCOPE = 'https://www.googleapis.com/auth/drive.file'
API = 'https://www.googleapis.com/drive/v3/files'
NAMES = [
    'linux_cp313_33fd64f0cedd5373_461a04f0.tar',
    'source_inputs_b7dc1409faec8592abfa3791edb389d4e47aaeb4e1c9640c45872c7ead0da457.tar',
    'native_cp313_d9065e6c064cdcee.tar',
]


def require_existing_scope(info):
    scopes = info.get('scopes',info.get('scope',[]))
    if isinstance(scopes,str):
        scopes = scopes.split()
    if not isinstance(scopes,list) or DRIVE_SCOPE not in scopes:
        raise ValueError('Existing credential does not declare drive.file; no scope expansion')
    return scopes


def read_response(response, limit):
    out = bytearray()
    for chunk in response.iter_content(8192):
        out.extend(chunk)
        if len(out)>limit:
            raise ValueError('Bounded provider response exceeded')
    return bytes(out)


def list_project_objects(session):
    # No general Drive inventory or user-file listing.
    query = 'trashed=false and ('+' or '.join("name = '"+n+"'" for n in NAMES)+')'
    with session.get(API,params={'q':query,'fields':'files(id,name,size),nextPageToken','pageSize':20},
                     timeout=(10,25),stream=True,allow_redirects=False) as response:
        if response.status_code!=200:
            reasons = []
            try:
                error = json.loads(read_response(response,8192)).get('error',{})
                for item in error.get('errors',[])+error.get('details',[]):
                    value = item.get('reason')
                    if isinstance(value,str) and value.replace('_','').isalnum():
                        reasons.append(value)
            except (ValueError,TypeError):
                pass
            return {'status':'PROJECT_OBJECT_VISIBILITY_UNAVAILABLE','http_status':response.status_code,
                    'provider_reasons':sorted(set(reasons))},[]
        obj = json.loads(read_response(response,65536))
    files = obj.get('files',[])
    public = [{'name':f['name'],'bytes':int(f.get('size',0))} for f in files]
    return {'status':'EXACT_PROJECT_NAMES_QUERIED','visible':public,'page_truncated':bool(obj.get('nextPageToken'))},files


def perform_probe(session, contract, private):
    if contract.get('status')!='AUTHORIZED_EXISTING_SCOPE_SMALL_API_PROBE' or contract.get('max_writes')!=1:
        raise ValueError('Explicit finite existing-scope probe contract required')
    probe = contract['probe_id']
    if not isinstance(probe,str) or len(probe)!=32 or any(c not in '0123456789abcdef' for c in probe):
        raise ValueError('Fixed probe UUID required')
    body = json.dumps({'schema':'doastra.drive.api.probe.v1','probe_id':probe,
                       'owner':'01a158e1-23f9-7570-80d0-b95fceef8c86'},sort_keys=True).encode()
    if len(body)>min(4096,contract['max_probe_bytes']):
        raise ValueError('Probe body exceeds frozen bound')
    private.mkdir(parents=True,exist_ok=True)
    # An uncertain POST result is never submitted twice. Preserve the marker.
    marker = private/(probe+'.WRITE_REQUESTED.json')
    with marker.open('x',encoding='utf-8') as out:
        json.dump({'probe_id':probe,'status':'WRITE_REQUESTED_RESULT_NOT_YET_KNOWN'},out)
    metadata = {'name':'doastra_cloud_push_20261021_probe_'+probe+'.json',
                'mimeType':'application/json', 'appProperties':{'doastra_probe_id':probe}}
    boundary = 'doastra_'+probe
    data = (('--'+boundary+'\r\nContent-Type: application/json; charset=UTF-8\r\n\r\n').encode()
            +json.dumps(metadata).encode()+('\r\n--'+boundary+'\r\nContent-Type: application/json\r\n\r\n').encode()
            +body+('\r\n--'+boundary+'--\r\n').encode())
    with session.post('https://www.googleapis.com/upload/drive/v3/files',
                      params={'uploadType':'multipart','fields':'id,size'},
                      headers={'Content-Type':'multipart/related; boundary='+boundary},data=data,
                      timeout=(10,25),stream=True,allow_redirects=False) as response:
        if response.status_code not in (200,201):
            return {'status':'API_WRITE_NOT_CONFIRMED','http_status':response.status_code,'repost_allowed':False}
        obj = json.loads(read_response(response,8192))
    identity = obj.get('id')
    if not isinstance(identity,str) or not identity or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in identity):
        raise ValueError('Provider did not supply a valid object identity')
    (private/(probe+'.OBJECT.json')).write_text(json.dumps({'id':identity,'probe_id':probe}),encoding='utf-8')
    with session.get(API+'/'+identity,params={'alt':'media'},timeout=(10,25),stream=True,allow_redirects=False) as response:
        if response.status_code!=200:
            return {'status':'API_WRITE_ACKNOWLEDGED_READBACK_UNVERIFIED','http_status':response.status_code,'repost_allowed':False}
        returned = read_response(response,4096)
    if returned!=body:
        raise ValueError('Independent provider readback content differs')
    return {'status':'SMALL_OBJECT_PROVIDER_READBACK_PASS','bytes':len(body),
            'sha256':hashlib.sha256(body).hexdigest(),'probe_id':probe,
            'private_identity_file':str((private/(probe+'.OBJECT.json')).relative_to(ROOT)),
            'scope':'This new tiny API object only; no VM, old input access, training recovery or mount qualification',
            'repost_allowed':False}


def result_exit_code(result):
    if result.get('status')=='PROVIDER_PROBE_UNVERIFIED':
        return 1
    if result.get('existing_project_inputs',{}).get('status')!='EXACT_PROJECT_NAMES_QUERIED':
        return 2
    write = result.get('small_write_probe')
    return 1 if write and write.get('status')!='SMALL_OBJECT_PROVIDER_READBACK_PASS' else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--contract',type=Path)
    args = parser.parse_args()
    # This known private credential path is read only; never print the contents.
    info = json.loads((ROOT/'.runtime/colab_cli_20261020/private/token.json').read_text(encoding='utf-8'))
    scopes = require_existing_scope(info)
    from google.oauth2.credentials import Credentials
    from google.auth.transport.requests import AuthorizedSession
    session = AuthorizedSession(Credentials.from_authorized_user_info(info,scopes=scopes))
    result = {'observed_at_utc':datetime.now(timezone.utc).isoformat(),'new_oauth_scopes':False,'vm_allocations':0}
    try:
        visibility, identities = list_project_objects(session)
        result['existing_project_inputs'] = visibility
        PRIVATE.mkdir(parents=True,exist_ok=True)
        (PRIVATE/'project_object_ids.json').write_text(json.dumps(identities),encoding='utf-8')
        if args.contract and visibility.get('status')=='EXACT_PROJECT_NAMES_QUERIED':
            contract = json.loads(args.contract.read_text(encoding='utf-8'))
            result['small_write_probe'] = perform_probe(session,contract,PRIVATE)
        elif args.contract:
            result['small_write_probe'] = {'status':'NOT_ATTEMPTED_API_PREFLIGHT_DENIED','new_scope_requested':False}
    except Exception as error:
        result['status'] = 'PROVIDER_PROBE_UNVERIFIED'
        result['error_type'] = type(error).__name__
        # No exception body, credentials, provider error HTML or signed URLs.
    finally:
        session.close()
    (BASE/'PROVIDER_API_PROBE_RESULT.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result))
    raise SystemExit(result_exit_code(result))


if __name__=='__main__':
    main()
