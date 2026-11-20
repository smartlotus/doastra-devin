import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from research.can_kaggle_20261026.runtime012_stage import root_actions as a

class FakeApi:
    def __init__(self,fail=False):self.fail=fail;self.calls=[];self.with_retry=lambda f,*x,**kw:f()
    def dataset_list_with_response(self,**kwargs):return SimpleNamespace(datasets=[],next_page_token=None)
    def dataset_create_new(self,*args,**kwargs):
        self.calls.append((args,kwargs))
        if self.fail:raise RuntimeError('synthetic unknown response')
        return SimpleNamespace(to_dict=lambda:dict(ref=a.DATASET))

class ActionsTests(unittest.TestCase):
    def test_private_create_once_and_replay_rejection(self):
        with tempfile.TemporaryDirectory(dir=a.BASE) as tmp,patch.object(a,'BASE',Path(tmp)),patch.object(a,'check',return_value={}):
            api=FakeApi();a.create_once(api)
            self.assertFalse(api.calls[0][1]['public'])
            self.assertEqual(api.calls[0][1]['dir_mode'],'skip')
            with self.assertRaises(FileExistsError):a.create_once(api)
            self.assertEqual(len(api.calls),1)
    def test_unknown_mutation_retains_intent_and_no_replay(self):
        with tempfile.TemporaryDirectory(dir=a.BASE) as tmp,patch.object(a,'BASE',Path(tmp)),patch.object(a,'check',return_value={}):
            api=FakeApi(fail=True)
            with self.assertRaises(RuntimeError):a.create_once(api)
            self.assertTrue((a.BASE/'upload/ERROR.json').exists())
            with self.assertRaises(FileExistsError):a.create_once(api)
    def test_submission_rejects_different_expected_binding(self):
        with patch.object(a,'check',return_value={'expected_mounts':['proposed']}):
            with self.assertRaises(ValueError):a.submit_once(None,expected_mounts=[])
    def test_expected_binding_does_not_replace_input_readback(self):
        with patch.object(a,'check',return_value={'expected_mounts':['proposed']}),patch.object(a,'read',side_effect=RuntimeError('readback still required')):
            with self.assertRaisesRegex(RuntimeError,'readback still required'):
                a.submit_once(None,expected_mounts=['proposed'])

if __name__=='__main__':unittest.main()
