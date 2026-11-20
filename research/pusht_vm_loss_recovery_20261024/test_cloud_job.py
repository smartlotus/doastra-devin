import copy
import json
from pathlib import Path
import unittest
from .cloud_job import validate


class ScopeTests(unittest.TestCase):
    def setUp(self):
        self.scope=json.loads(Path(__file__).with_name('SCOPE.json').read_bytes())
        self.cfg={'task_id':self.scope['task_id']}

    def test_absence_is_accepted_without_invented_release(self):
        validate(self.scope,self.cfg,'fresh-verifier',1792788000)
        self.assertFalse(self.scope['original_release_confirmed'])

    def test_active_endpoint_or_wrong_workload_is_rejected(self):
        for field,value in [('optimizer_updates',1),('replacement_attempts',1)]:
            scope=copy.deepcopy(self.scope);scope[field]=value
            with self.assertRaises(ValueError):validate(scope,self.cfg,'fresh',1792788000)
        scope=copy.deepcopy(self.scope);scope['original_absence']['uuid']['endpoint']='original'
        with self.assertRaises(ValueError):validate(scope,self.cfg,'fresh',1792788000)

    def test_original_boot_and_old_observation_time_rejected(self):
        with self.assertRaises(ValueError):
            validate(self.scope,self.cfg,self.scope['expected']['producer_boot_id'],1792788000)
        with self.assertRaises(ValueError):validate(self.scope,self.cfg,'fresh',0)
