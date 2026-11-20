import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from research.act_rejected_backup_continue_20261024 import ROOT,open_once,validate_rejection


class Response:
    def __init__(self,code,location=None):self.status_code=code;self.headers={'Location':location}
    def close(self):pass


class API:
    def __init__(self,exists=False,fail=False):self.calls=[];self.exists=exists;self.fail=fail
    def request(self,method,url,**kwargs):
        self.calls.append((method,kwargs))
        if method=='GET':return Response(200 if self.exists else 404)
        if self.fail:raise TimeoutError('fixture unknown')
        return Response(200,'https://www.googleapis.com/upload/drive/v3/files?upload_id=fixture')


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=ROOT/'.runtime');self.p=Path(self.temp.name)
        self.state=dict(file_id='1oZZAEkhI1DJ8lHFUOMdTzRO7mmcdpcK2',line='mainline',generation='fixed',bytes=8,sha256='a'*64,parent='parent',status='SESSION_REQUESTED',offset=0)
        self.tr=SimpleNamespace(API='https://www.googleapis.com/drive/v3/',FIELDS='id,size')
        self.save=lambda p,v:p.write_text(json.dumps(v))
    def tearDown(self):self.temp.cleanup()
    def test_same_id_and_exclusive_single_post(self):
        api=API();before=dict(self.state);open_once(api,self.tr,self.state,self.p,self.save)
        self.assertEqual(api.calls[1][1]['json']['id'],self.state['file_id']);self.assertEqual(self.state,before)
        self.assertEqual(json.loads((self.p/'uploads/mainline-fixed.json').read_text())['status'],'SESSION_OPEN')
        with self.assertRaises(FileExistsError):open_once(api,self.tr,self.state,self.p,self.save)
        self.assertEqual(sum(m=='POST' for m,_ in api.calls),1)
    def test_existing_object_refuses_post(self):
        api=API(exists=True)
        with self.assertRaises(ValueError):open_once(api,self.tr,self.state,self.p,self.save)
        self.assertEqual([m for m,_ in api.calls],['GET'])
    def test_unknown_new_post_never_replays(self):
        api=API(fail=True)
        with self.assertRaises(TimeoutError):open_once(api,self.tr,self.state,self.p,self.save)
        with self.assertRaises(FileExistsError):open_once(api,self.tr,self.state,self.p,self.save)
        self.assertEqual(sum(m=='POST' for m,_ in api.calls),1)
        self.assertFalse((self.p/'uploads').exists())
    def test_transport_unknown_and_started_upload_rejected(self):
        failure=dict(provider_http_error='PROVIDER_HTTP_403',case_id='ACT-FAILED2750-EVIDENCE-PRESERVATION-20261024',generation='fixed')
        request=dict(line='mainline',generation='fixed',asset=dict(bytes=8,sha256='a'*64))
        validate_rejection(self.state,failure,request)
        for changed in (dict(self.state,offset=1),dict(self.state,upload_url='private'),dict(self.state,file_id='different')):
            with self.assertRaises(ValueError):validate_rejection(changed,failure,request)
        with self.assertRaises(ValueError):validate_rejection(self.state,dict(failure,provider_http_error=None),request)


if __name__=='__main__':unittest.main()
