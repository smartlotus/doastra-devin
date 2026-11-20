from contextlib import contextmanager
import copy
import json
from types import SimpleNamespace as NS
import unittest
from research.kaggle_adapter_20261024.kernel_transport044 import adapter as a


class Tests(unittest.TestCase):
    def fixture(self):
        notebook=dict(nbformat=4,cells=[dict(cell_type='code',source=['x=1\n'])])
        submission=dict(kernelId=a.KERNEL_ID,versionNumber=1,ref='/code/'+a.REF)
        source=dict(metadata=dict(id=a.KERNEL_ID,currentVersionNumber=1,ref='/code/'+a.REF,isPrivate=True),
                    blob=dict(source=json.dumps(notebook)))
        listing=NS(next_page_token=None,files=[NS(file_name=a.MEMBER,url='https://storage.googleapis.com/object/opaque?sig=secret')])
        calls=[]
        class Service:
            def get_kernel(self,request):
                calls.append(('source',request.to_dict()));return NS(to_dict=lambda:source)
            def list_kernel_session_output(self,request):
                calls.append(('list',request.to_dict()));return listing
        class API:
            @contextmanager
            def build_kaggle_client(self):yield NS(kernels=NS(kernels_api_client=Service()))
        response=NS(status_code=200,url=listing.files[0].url,request=NS(url=listing.files[0].url,method='GET',headers={'Accept':'*/*'}),
                    headers={'Content-Length':str(a.ROW['bytes']),'ETag':'"archive-v1"'},close=lambda:None)
        def get(url,**kwargs):calls.append(('get',kwargs));return response
        return API(),(submission,notebook),source,listing,response,get,calls
    def test_actual_sdk_requests_pin_v1_and_opaque_url_is_not_filename(self):
        api,binding,source,listing,response,get,calls=self.fixture()
        returned,proof=a.exact_response(api,binding=binding,get=get)
        self.assertIs(returned,response);self.assertEqual(proof['member'],a.MEMBER)
        self.assertEqual(calls[0][1]['versionLabel'],'v1');self.assertEqual(calls[1][1]['versionLabel'],'v1')
        self.assertEqual(calls[0][1]['kernelSlug'],'act-feedback-six-windows039')
        self.assertTrue(calls[2][1]['verify']);self.assertTrue(calls[2][1]['stream'])
        self.assertNotIn('headers',calls[2][1]);self.assertNotIn('auth',calls[2][1])
        self.assertEqual(a.entity(response)['filename'],'MEASUREMENT.tar')
        self.assertFalse(a.entity(response)['zipped'])
    def test_latest_or_different_source_fails_before_output_listing(self):
        for wrong in ('version','id','source'):
            api,binding,source,listing,response,get,calls=self.fixture()
            if wrong=='version':source['metadata']['currentVersionNumber']=2
            elif wrong=='id':source['metadata']['id']+=1
            else:source['blob']['source']=json.dumps(dict(nbformat=4,cells=[dict(cell_type='code',source='x=2\n')]))
            with self.assertRaises(ValueError):a.exact_response(api,binding=binding,get=get)
            self.assertEqual(len(calls),1)
    def test_missing_duplicate_or_paginated_member_rejected_before_get(self):
        for wrong in ('missing','duplicate','pagination'):
            api,binding,source,listing,response,get,calls=self.fixture()
            if wrong=='missing':listing.files=[]
            elif wrong=='duplicate':listing.files*=2
            else:listing.next_page_token='next'
            with self.assertRaises(ValueError):a.exact_response(api,binding=binding,get=get)
            self.assertEqual(len(calls),2)
    def test_changed_length_and_weak_entity_rejected(self):
        api,binding,source,listing,response,get,calls=self.fixture()
        response.headers['Content-Length']='1'
        with self.assertRaises(ValueError):a.exact_response(api,binding=binding,get=get)
        response.headers['Content-Length']=str(a.ROW['bytes']);response.headers['ETag']='W/"weak"'
        with self.assertRaises(a.ranges.ResumeRejected):a.entity(response)


if __name__=='__main__':unittest.main()
