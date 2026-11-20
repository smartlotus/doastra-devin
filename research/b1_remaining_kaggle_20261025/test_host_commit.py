from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock
import unittest
from .host_commit import commit, revalidate, expected, PARENT
from research.pusht_formal_act_20261024.portable_unit.manifest import sha


class HostCommitTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory(dir='.runtime')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.obj = self.root/'fixture.bin'; self.obj.write_bytes(b'not-a-scientific-capsule')
        self.binding = dict(runtime_revision_sha256='1'*64, source_acceptance_sha256='2'*64,
                            model_id='dose30_seed886102', step=1000,
                            capsule_sha256=sha(self.obj), capsule_bytes=self.obj.stat().st_size)
        self.namespace = dict(line='b1', parent_id=PARENT)
        self.store = Mock()
        self.store.private = self.root/'store-private'
        self.store.put.return_value = dict(expected(self.obj, self.binding), file_id='fixture')
        self.store.api.verify_bytes.return_value = self.binding['capsule_bytes']
        self.store.api.metadata.return_value = dict(parents=[PARENT],
            size=self.binding['capsule_bytes'],appProperties=dict(doastra_line='b1',sha256=self.binding['capsule_sha256']))

    def test_success_then_read_only_revalidation(self):
        folder = self.root/'attempt'
        result = commit(self.store,self.namespace,self.obj,self.binding,folder)
        self.assertFalse(result['successor_admitted'])
        self.assertEqual(revalidate(self.store,self.obj,self.binding,folder), result)
        self.assertEqual(self.store.put.call_count,1)
        self.assertEqual(self.store.api.verify_bytes.call_count,1)

    def test_unknown_upload_keeps_attempt_and_forbids_replay(self):
        folder = self.root/'attempt'; self.store.put.side_effect = TimeoutError()
        with self.assertRaises(TimeoutError):
            commit(self.store,self.namespace,self.obj,self.binding,folder)
        self.assertTrue((folder/'INTENT.json').is_file())
        self.assertFalse((folder/'COMMITTED.json').exists())
        with self.assertRaises(FileExistsError):
            commit(self.store,self.namespace,self.obj,self.binding,folder)
        self.assertEqual(self.store.put.call_count,1)

    def test_changed_bytes_and_completed_model_rejected_before_provider(self):
        for b in (dict(self.binding,model_id='dose30_seed886101'),
                  dict(self.binding,capsule_sha256='3'*64)):
            with self.assertRaises(ValueError):
                commit(self.store,self.namespace,self.obj,b,self.root/'attempt')
        self.store.put.assert_not_called();self.store.bind_namespace.assert_not_called()

    def test_wrong_provider_or_corrupt_readback_not_accepted(self):
        self.store.put.return_value['parent_id']='wrong'
        with self.assertRaises(ValueError):
            commit(self.store,self.namespace,self.obj,self.binding,self.root/'wrong')
        self.assertFalse((self.root/'wrong/COMMITTED.json').exists())
        self.store.put.return_value['parent_id']=PARENT
        # A failed immutable attempt cannot be resubmitted under another folder.
        self.binding=dict(self.binding,step=2000)
        self.store.put.return_value=dict(expected(self.obj,self.binding),file_id='fixture')
        commit(self.store,self.namespace,self.obj,self.binding,self.root/'good')
        self.store.api.verify_bytes.return_value=0
        with self.assertRaises(ValueError):
            revalidate(self.store,self.obj,self.binding,self.root/'good')

    def test_new_host_folder_cannot_hide_existing_provider_attempt(self):
        wanted=expected(self.obj,self.binding)
        p=self.store.private/'uploads'/('b1-'+wanted['generation']+'.json')
        p.parent.mkdir(parents=True);p.write_text('{}')
        with self.assertRaises(ValueError):
            commit(self.store,self.namespace,self.obj,self.binding,self.root/'new-folder')
        self.store.put.assert_not_called()

    def test_matching_bytes_in_wrong_actual_folder_rejected(self):
        folder=self.root/'attempt'
        commit(self.store,self.namespace,self.obj,self.binding,folder)
        self.store.api.metadata.return_value['parents']=['wrong']
        with self.assertRaises(ValueError):
            revalidate(self.store,self.obj,self.binding,folder)
        self.store.api.verify_bytes.assert_not_called()

    def test_two_host_directories_share_one_exclusive_generation(self):
        commit(self.store,self.namespace,self.obj,self.binding,self.root/'first')
        with self.assertRaises(FileExistsError):
            commit(self.store,self.namespace,self.obj,self.binding,self.root/'second')
        self.assertEqual(self.store.put.call_count,1)


if __name__ == '__main__': unittest.main()
