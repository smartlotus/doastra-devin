import copy
import unittest
from types import SimpleNamespace
from .adapter import canonical, validate_plan, make_ensure, bootstrap_main


class PrefixOrderTests(unittest.TestCase):
    def test_reordering_only_and_no_mutation(self):
        plan = {'metadata': [{'path': 'work/A', 'sha256': 'a'},
                            {'path': 'WORKER', 'sha256': 'b'}], 'counts': [7, 1, 376]}
        before = copy.deepcopy(plan)
        reversed_plan = dict(plan, metadata=list(reversed(plan['metadata'])))
        self.assertEqual(canonical(plan), canonical(reversed_plan))
        self.assertEqual(plan, before)
        changed = copy.deepcopy(plan); changed['metadata'][0]['sha256'] = 'wrong'
        self.assertNotEqual(canonical(changed), canonical(plan))
        changed = dict(plan, counts=[8, 0, 376])
        self.assertNotEqual(canonical(changed), canonical(plan))

    def test_duplicate_paths_refused(self):
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            canonical({'metadata': [{'path': 'a'}, {'path': 'a'}]})

    def test_no_original_global_mutation(self):
        import importlib
        r = importlib.import_module('research.act_eval_resume_20261024.restore')
        p = importlib.import_module('research.act_eval_resume_20261024.preload')
        original = r.validate_plan, p.validate_plan, p.restore
        adapted = make_ensure(r, p)
        self.assertEqual(original, (r.validate_plan, p.validate_plan, p.restore))
        self.assertIsNot(adapted, p.ensure)

    def test_validation_still_checks_assets_and_all_plan_fields(self):
        actual = dict(metadata=[{'path':'a','sha256':'x'}, {'path':'B','sha256':'y'}],
            predecessor_run='old', contract={}, decision={}, predecessor_manifest={},
            successor_manifest={'continuation_id':'new'}, expected_counts={'FAILURE':7})
        seen=[]
        original=SimpleNamespace(asset=lambda root,row:seen.append(row), prepare=lambda *args:actual)
        reordered=dict(actual,metadata=list(reversed(actual['metadata'])))
        validate_plan('.',reordered,original)
        self.assertEqual(seen,reordered['metadata'])
        for changed in (dict(reordered,expected_counts={'FAILURE':8}),
                        dict(reordered,metadata=[{'path':'a','sha256':'changed'},actual['metadata'][1]])):
            with self.assertRaisesRegex(ValueError,'completed prefix changed'):
                validate_plan('.',changed,original)

    def test_existing_bootstrap_integration_binds_only_new_namespaces(self):
        import importlib
        from research.act_eval_suffix_kaggle_20261026.prospective_mainline003_diagnostics.runner import bootstrap_tree
        b=importlib.import_module('research.act_eval_suffix_20261024.bootstrap')
        r=importlib.import_module('research.act_eval_resume_20261024.restore')
        p=importlib.import_module('research.act_eval_resume_20261024.preload')
        main=bootstrap_main(b, None, r, p, bootstrap_tree)
        self.assertIsNot(main,b.main)
        self.assertNotIn('_prefix_ensure004',vars(b))
        self.assertIsNot(main.__globals__['_prefix_ensure004'],p.ensure)


if __name__ == '__main__':
    unittest.main()
