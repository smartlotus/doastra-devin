"""Real disk interruption/duplicate boundaries; fake provider, no cloud calls."""
from pathlib import Path
import tempfile
import time
import unittest

from scripts.colab_cli_20261020 import allocation_intent as a


class Provider:
    def __init__(self, directory, interrupt=False, proposal=False):
        self.directory, self.interrupt, self.proposal = directory, interrupt, proposal
        self.posts, self.gets, self.binds = [], [], 0

    def assign(self, notebook_uuid):
        saved = a.read(self.directory / 'INTENT.json')
        if saved['notebook_uuid'] != notebook_uuid:
            raise RuntimeError('Intent did not precede assign')
        self.posts.append(notebook_uuid)
        return dict(endpoint='own-fixture-cpu', private_token='FIXTURE_ONLY')

    def get_existing(self, notebook_uuid):
        self.gets.append(notebook_uuid)
        return {} if self.proposal else dict(endpoint='own-fixture-cpu')

    def private_value(self, response):
        return response

    def existing_endpoint(self, response):
        return response.get('endpoint')

    def bind(self, intent, response):
        self.binds += 1
        if self.interrupt:
            raise RuntimeError('Injected failure after response, before store')


class IntentTests(unittest.TestCase):
    def scope(self):
        return dict(contract_id='fixture', alias='own-test', owner_thread='own-test',
            ticket_sha256='a'*64, maximum_assignments=1, accelerator='NONE',
            machine_shape='STANDARD', latest_request_epoch=time.time()+30,
            absolute_hard_deadline=time.time()+600, maximum_lease_seconds=300)

    def test_intent_precedes_provider_and_duplicate_never_posts(self):
        with tempfile.TemporaryDirectory() as name:
            p=Path(name); api=Provider(p)
            self.assertEqual(a.allocate_once(p,self.scope(),api),'own-fixture-cpu')
            with self.assertRaises(FileExistsError):a.allocate_once(p,self.scope(),api)
            self.assertEqual(len(api.posts),1)
            self.assertNotIn('private_token',a.read(p/'ASSIGNMENT_RETURN_RECEIPT.json'))

    def test_store_failure_retains_response_and_exact_GET_identity(self):
        with tempfile.TemporaryDirectory() as name:
            p=Path(name); api=Provider(p,interrupt=True)
            with self.assertRaises(RuntimeError):a.allocate_once(p,self.scope(),api)
            before=a.read(p/'INTENT.json');self.assertTrue((p/'private/ASSIGNMENT_RETURN.json').exists())
            actual=a.reconcile_same_request(p,api)
            self.assertEqual(api.gets,api.posts)
            self.assertEqual(len(api.posts),1)
            self.assertEqual(actual['original_hard_deadline'],before['hard_deadline'])
            self.assertEqual(api.binds,1)  # Read-only reconciliation did not bind.

    def test_GET_proposal_never_allocates_or_claims_endpoint(self):
        with tempfile.TemporaryDirectory() as name:
            p=Path(name);api=Provider(p,proposal=True)
            a.allocate_once(p,self.scope(),api)
            actual=a.reconcile_same_request(p,api)
            self.assertIsNone(actual['endpoint']);self.assertEqual(len(api.posts),1)
            self.assertFalse(actual['binding_performed'])

    def test_expired_window_refused_before_intent_or_provider(self):
        with tempfile.TemporaryDirectory() as name:
            p=Path(name);api=Provider(p);scope=self.scope();scope['latest_request_epoch']=time.time()-1
            with self.assertRaises(ValueError):a.allocate_once(p,scope,api)
            self.assertEqual(api.posts,[]);self.assertFalse((p/'INTENT.json').exists())


if __name__=='__main__':unittest.main()
