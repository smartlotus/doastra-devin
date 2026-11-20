"""Offline fault/continuation fixtures; never authorizes real provider or VM work."""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import tempfile
import time
import unittest
from unittest.mock import patch
import drive_transport as transport


class Response:
    def __init__(self,status=200,body=None,headers=None,data=b''):
        self.status_code=status;self.body=body;self.headers=headers or {};self.data=data;self.closed=False
    def json(self):return self.body
    def close(self):self.closed=True
    def iter_content(self,size):
        for start in range(0,len(self.data),size):yield self.data[start:start+size]


class FakeDrive:
    def __init__(self):
        self.next_id=0;self.metadata_store={};self.payloads={};self.sessions={};self.calls=[]
        self.interrupt_after_chunk=False;self.corrupt_readback=False;self.no_progress=False
    def new_id(self):self.next_id+=1;return 'fake_'+str(self.next_id)
    def metadata(self,file_id):return self.metadata_store[file_id]
    def request(self,method,url,expected=(200,),**kwargs):
        self.calls.append((method,url,kwargs))
        if method=='POST' and url==transport.API+'files':
            body=kwargs['json'];self.metadata_store[body['id']]=body
            return Response(body=body)
        if method=='POST':
            meta=kwargs['json'];session='https://www.googleapis.com/upload/drive/v3/files?upload_id='+meta['id']
            self.sessions[session]=dict(meta=meta,data=bytearray())
            return Response(headers={'Location':session})
        session=self.sessions[url]
        if kwargs['headers']['Content-Range'].startswith('bytes */'):
            count=len(session['data']);total=int(kwargs['headers']['Content-Range'].split('/')[1])
            return Response(200 if count==total else 308,headers={'Range':'bytes=0-'+str(count-1)} if count else {})
        if self.no_progress:return Response(308)
        block=kwargs['data'];session['data'].extend(block)
        total=int(kwargs['headers']['Content-Range'].split('/')[1])
        if len(session['data'])==total:
            meta=dict(session['meta']);data=bytes(session['data'])
            meta.update(size=str(total),md5Checksum=hashlib.md5(data).hexdigest())
            self.metadata_store[meta['id']]=meta;self.payloads[meta['id']]=data
        if self.interrupt_after_chunk:
            self.interrupt_after_chunk=False
            raise transport.TransportError('Injected ambiguous chunk acknowledgement')
        if len(session['data'])==total:
            return Response(200,body=meta)
        return Response(308,headers={'Range':'bytes=0-'+str(len(session['data'])-1)})
    def verify_bytes(self,file_id,expected_sha,max_bytes,output=None):
        if file_id not in self.payloads:
            for session in self.sessions.values():
                if session['meta']['id']==file_id:
                    meta=dict(session['meta']);data=bytes(session['data'])
                    meta.update(size=str(len(data)),md5Checksum=hashlib.md5(data).hexdigest())
                    self.metadata_store[file_id]=meta;self.payloads[file_id]=data
        data=self.payloads[file_id]
        if self.corrupt_readback:data+=b'bad'
        if len(data)>max_bytes or hashlib.sha256(data).hexdigest()!=expected_sha:
            raise transport.TransportError('Injected provider hash mismatch')
        if output:output.write(data)
        return len(data)


class Tests(unittest.TestCase):
    def test_refresh_and_short_credentials_are_distinct(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'short.json'
            transport.save(path,dict(access_token='secret',expires_at_epoch=time.time()+600,scopes=transport.SCOPES))
            self.assertEqual(transport.ShortAuth(path).bearer()[0],'secret')
            value=transport.read(path);value['refresh_token']='must-not-be-on-VM';transport.save(path,value)
            with self.assertRaises(transport.TransportError):transport.ShortAuth(path).bearer()
            value.pop('refresh_token');value['expires_at_epoch']=time.time()-1;transport.save(path,value)
            with self.assertRaises(transport.TransportError):transport.ShortAuth(path).bearer()

    def test_api_origin_and_errors_do_not_leak_tokens(self):
        calls=[]
        def request(*args,**kwargs):calls.append((args,kwargs));return Response(403,body={'error':'PRIVATE_BODY'})
        api=transport.DriveAPI(SimpleNamespace(bearer=lambda:('TOP_SECRET',None)),SimpleNamespace(request=request))
        with self.assertRaises(transport.TransportError) as err:api.request('GET',transport.API+'about')
        self.assertEqual(str(err.exception),'PROVIDER_HTTP_403')
        self.assertEqual(calls[0][1]['headers']['Authorization'],'Bearer TOP_SECRET')
        self.assertFalse(calls[0][1]['allow_redirects'])
        with self.assertRaises(transport.TransportError):api.request('POST','https://other.example/credential')
        self.assertEqual(len(calls),1)

    def test_provider_full_byte_hash_and_limit(self):
        session=SimpleNamespace(request=lambda *a,**kw:Response(data=b'abc'))
        api=transport.DriveAPI(SimpleNamespace(bearer=lambda:('token',None)),session)
        self.assertEqual(api.verify_bytes('id',hashlib.sha256(b'abc').hexdigest(),3),3)
        with self.assertRaises(transport.TransportError):api.verify_bytes('id','0'*64,3)
        with self.assertRaises(transport.TransportError):api.verify_bytes('id',hashlib.sha256(b'abc').hexdigest(),2)

    def test_single_generation_upload_reuses_id_without_rewrite(self):
        with tempfile.TemporaryDirectory() as temp:
            directory=Path(temp);source=directory/'source';source.write_bytes(b'fixedbytes')
            api=FakeDrive();store=transport.Store(api,directory/'private');sha=transport.digest(source)['sha256']
            first=store.put(source,'b1','g001',sha,100)
            mutations=len([c for c in api.calls if c[0]!='GET'])
            second=store.put(source,'b1','g001',sha,100)
            self.assertEqual(first,second)
            self.assertEqual(len([c for c in api.calls if c[0]!='GET']),mutations)
            self.assertEqual(first['tier'],'PROVIDER_API_FULL_BYTE_SHA256_READBACK')

    def test_generation_change_and_wrong_frozen_hash_refused(self):
        with tempfile.TemporaryDirectory() as temp:
            directory=Path(temp);source=directory/'source';source.write_bytes(b'old')
            api=FakeDrive();store=transport.Store(api,directory/'private');sha=transport.digest(source)['sha256']
            with self.assertRaises(transport.TransportError):store.put(source,'b1','g001','0'*64,100)
            self.assertEqual(api.calls,[])
            store.put(source,'b1','g001',sha,100);before=len(api.calls);source.write_bytes(b'new')
            with self.assertRaises(transport.TransportError):store.put(source,'b1','g001',transport.digest(source)['sha256'],100)
            self.assertEqual(len(api.calls),before)

    def test_ambiguous_chunk_queries_same_session_then_continues(self):
        with tempfile.TemporaryDirectory() as temp,patch.object(transport,'CHUNK',4):
            directory=Path(temp);source=directory/'source';source.write_bytes(b'abcdefghij')
            api=FakeDrive();api.interrupt_after_chunk=True;store=transport.Store(api,directory/'private');sha=transport.digest(source)['sha256']
            with self.assertRaises(transport.TransportError):store.put(source,'b1','g001',sha,20)
            journal=transport.read(directory/'private/uploads/b1-g001.json');file_id=journal['file_id']
            self.assertEqual(journal['status'],'CHUNK_IN_FLIGHT')
            receipt=store.put(source,'b1','g001',sha,20)
            self.assertEqual(receipt['file_id'],file_id)
            upload_posts=[c for c in api.calls if c[0]=='POST' and c[1]!=transport.API+'files']
            self.assertEqual(len(upload_posts),1)
            queries=[c for c in api.calls if c[0]=='PUT' and c[2]['headers']['Content-Range'].startswith('bytes */')]
            self.assertEqual(len(queries),1)
            self.assertEqual(api.payloads[file_id],b'abcdefghij')

    def test_corrupt_provider_readback_never_commits(self):
        with tempfile.TemporaryDirectory() as temp:
            directory=Path(temp);source=directory/'source';source.write_bytes(b'abc')
            api=FakeDrive();api.corrupt_readback=True;store=transport.Store(api,directory/'private')
            with self.assertRaises(transport.TransportError):store.put(source,'can','g001',transport.digest(source)['sha256'],10)
            state=transport.read(directory/'private/uploads/can-g001.json')
            self.assertNotEqual(state['status'],'COMMITTED');self.assertNotIn('receipt',state)

    def test_no_progress_ack_does_not_loop(self):
        with tempfile.TemporaryDirectory() as temp:
            directory=Path(temp);source=directory/'source';source.write_bytes(b'abc')
            api=FakeDrive();api.no_progress=True;store=transport.Store(api,directory/'private')
            with self.assertRaises(transport.TransportError):store.put(source,'can','g001',transport.digest(source)['sha256'],10)
            self.assertEqual(len([c for c in api.calls if c[0]=='PUT']),1)

    def test_different_lines_have_separate_provider_folders(self):
        with tempfile.TemporaryDirectory() as temp:
            api=FakeDrive();store=transport.Store(api,Path(temp))
            first=store.namespace('mainline');second=store.namespace('b1')
            self.assertNotEqual(first,second);self.assertEqual(first,store.namespace('mainline'))
            with self.assertRaises(transport.TransportError):store.namespace('unrelated')

    def test_ambiguous_final_chunk_recovers_without_new_upload(self):
        with tempfile.TemporaryDirectory() as temp:
            directory=Path(temp);source=directory/'source';source.write_bytes(b'abc')
            api=FakeDrive();api.interrupt_after_chunk=True;store=transport.Store(api,directory/'private')
            sha=transport.digest(source)['sha256']
            with self.assertRaises(transport.TransportError):store.put(source,'b1','final',sha,10)
            self.assertEqual(store.put(source,'b1','final',sha,10)['bytes'],3)
            self.assertEqual(len([c for c in api.calls if c[0]=='POST' and c[1]!=transport.API+'files']),1)

    def test_generation_lock_has_one_writer(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'generation.lock'
            with transport.lock(path):
                with self.assertRaises(BlockingIOError):
                    with transport.lock(path):pass
            with transport.lock(path):pass

    def test_saved_login_refreshes_automatically_without_consent(self):
        from google.oauth2.credentials import Credentials
        with tempfile.TemporaryDirectory() as temp:
            directory=Path(temp);transport.save(directory/'token.json',{'scopes':transport.SCOPES})
            class Saved:
                scopes=transport.SCOPES;valid=False;token='old';expiry=None;refresh_calls=0
                def refresh(self,request):self.refresh_calls+=1;self.valid=True;self.token='new'
                def to_json(self):return json.dumps({'scopes':self.scopes,'refresh_token':'PRIVATE_REFRESH'})
            saved=Saved()
            with patch.object(Credentials,'from_authorized_user_info',return_value=saved):
                auth=transport.LocalAuth(directory)
                self.assertEqual(auth.bearer()[0],'new');self.assertEqual(auth.bearer()[0],'new')
                self.assertEqual(saved.refresh_calls,1)
            self.assertEqual(transport.read(directory/'token.json')['refresh_token'],'PRIVATE_REFRESH')

    def test_path_resolve_is_unique_and_not_content_verification(self):
        replies=[{'files':[{'id':'folder1','mimeType':'application/vnd.google-apps.folder'}]},
                 {'files':[{'id':'input1','size':'3','sha256Checksum':'a'*64}]}]
        session=SimpleNamespace(request=lambda *a,**kw:Response(body=replies.pop(0)))
        api=transport.DriveAPI(SimpleNamespace(bearer=lambda:('token',None)),session)
        result=api.resolve_path('MyDrive/exact/input.tar','a'*64,3)
        self.assertEqual(result['file_id'],'input1');self.assertTrue(result['content_verification_required'])
        with self.assertRaises(transport.TransportError):api.resolve_path('MyDrive/../input','a'*64,3)

    def test_path_duplicate_truncated_and_wrong_size_are_refused(self):
        for page in ({'files':[{'id':'a'},{'id':'b'}]},
                     {'files':[{'id':'a'}],'nextPageToken':'more'},
                     {'files':[{'id':'a','size':'5'}]}, {'files':[]}):
            session=SimpleNamespace(request=lambda *a,**kw:Response(body=page))
            api=transport.DriveAPI(SimpleNamespace(bearer=lambda:('token',None)),session)
            with self.subTest(page=page),self.assertRaises(transport.TransportError):
                api.resolve_path('MyDrive/exact','a'*64,3)

    def test_vm_namespace_import_reuses_existing_folder_and_refuses_other_line(self):
        with tempfile.TemporaryDirectory() as temp:
            directory=Path(temp);api=FakeDrive();local=transport.Store(api,directory/'local')
            folder=local.namespace('b1');post_count=len(api.calls)
            api.auth=transport.ShortAuth(directory/'unused_short.json');vm=transport.Store(api,directory/'vm')
            with self.assertRaises(transport.TransportError):vm.namespace('b1')
            manifest=dict(schema='doastra.drive.namespace.v1',line='b1',parent_id=folder,
                          app_property_key='doastra_line',app_property_value='b1')
            with self.assertRaises(transport.TransportError):vm.bind_namespace(manifest,'can')
            self.assertEqual(vm.bind_namespace(manifest,'b1')['parent_id'],folder)
            self.assertEqual(vm.namespace('b1'),folder);self.assertEqual(len(api.calls),post_count)


if __name__=='__main__':unittest.main()
