import unittest
from types import SimpleNamespace as N
from unittest.mock import patch
from requests.exceptions import HTTPError
from . import batch_bridge as b

class InventoryTests(unittest.TestCase):
    def response(self,code):return HTTPError('fixture',response=N(status_code=code))
    def witness(self):return N(to_dict=lambda:dict(metadata=dict(ref='lotus30/known',id=123,isPrivate=True)))
    def api(self,pages):
        from unittest.mock import Mock
        return N(kernels_list_with_response=Mock(side_effect=pages))
    def page(self,refs=(),token=None):return N(kernels=[N(ref=r) for r in refs],next_page_token=token)
    def test_filtered_inventory_with_403_is_explicitly_unknown(self):
        api=self.api([self.page()])
        with patch('research.b1_remaining_kaggle_20261025.provider_snapshot.sdk_read',side_effect=[self.witness(),self.response(403),self.response(403)]):
            proof=b.targeted_absence(api,'lotus30/new',{'ref':'lotus30/known'})
        self.assertEqual(proof['basis'],'AUTHENTICATED_FILTERED_OWN_INVENTORY_NO_MATCH')
        self.assertFalse(proof['absolute_absence_verified']);self.assertEqual(proof['reads']['get_kernel']['http_status'],403)
        self.assertEqual(api.kernels_list_with_response.call_args.kwargs['search'],'new')
    def test_target_placeholder_exception_duplicate_cursor_refuse(self):
        for pages in ([self.page(['lotus30/new'])],[self.page([''])],[TimeoutError()],
                      [self.page(token='x'),self.page(token='x')],
                      [self.page(['lotus30/a'],token='x'),self.page(['lotus30/a'])]):
            with patch('research.b1_remaining_kaggle_20261025.provider_snapshot.sdk_read',return_value=self.witness()):
                with self.assertRaises(Exception):b.targeted_absence(self.api(pages),'lotus30/new',{'ref':'lotus30/known'})
    def test_all_filtered_pages_checked_and_bound(self):
        for pages in ([self.page(token='a'),self.page(['lotus30/new'])],
                      [self.page(token=str(i)) for i in range(8)]):
            with patch('research.b1_remaining_kaggle_20261025.provider_snapshot.sdk_read',return_value=self.witness()):
                with self.assertRaises(ValueError):b.targeted_absence(self.api(pages),'lotus30/new',{'ref':'lotus30/known'})
    def test_private_witness_and_successful_target_get_refuse(self):
        for metadata in (dict(ref='other/known',id=123,isPrivate=True),dict(ref='lotus30/known',id=123,isPrivate=False)):
            with patch('research.b1_remaining_kaggle_20261025.provider_snapshot.sdk_read',return_value=N(to_dict=lambda:dict(metadata=metadata))):
                with self.assertRaises(ValueError):b.targeted_absence(self.api([]),'lotus30/new',{'ref':'lotus30/known'})
        with patch('research.b1_remaining_kaggle_20261025.provider_snapshot.sdk_read',side_effect=[self.witness(),self.witness()]):
            with self.assertRaises(ValueError):b.targeted_absence(self.api([self.page()]),'lotus30/new',{'ref':'lotus30/known'})

if __name__=='__main__':unittest.main()
