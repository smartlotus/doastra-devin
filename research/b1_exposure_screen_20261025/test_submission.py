from types import SimpleNamespace
import unittest
from .submit_qualification import index,validate_index


class SubmissionTests(unittest.TestCase):
    def test_missing_and_changed_bytes_rejected(self):
        assets={'training.bin':{'bytes':123}}
        for files in ({},{'training.bin':122,'BINDING.json':4}):
            with self.assertRaises(ValueError):validate_index(files,assets,4)
        validate_index({'training.bin':123,'BINDING.json':4},assets,4)
    def test_repeating_pagination_fails(self):
        class API:
            def dataset_list_files(self,*args,**kwargs):
                return SimpleNamespace(error_message='',dataset_files=[],next_page_token='same')
        with self.assertRaises(ValueError):index(API(),'fixture')


if __name__=='__main__':unittest.main()
