"""Counts reach the new actual worker budget call, without importing torch."""
import ast
from pathlib import Path
import unittest

from research.pusht_act_pool_20261021.portable_unit.recipe import validate_model_recipe
from research.pusht_act_pool_20261021.portable_unit.environment import budget_check


def recipe(seeds):
    return dict(optimization_seeds=seeds, dose_sizes=[24,96], updates_per_model=5000,
                micro_batch=4, accumulation=4, effective_batch=16,
                model_order=[dict(id=f'{dose}_{seed}',dose=dose,seed=seed)
                             for seed in seeds for dose in (24,96)],
                evaluation_root_ids=list(range(2036103200,2036103248)))


class RecipeTests(unittest.TestCase):
    def test_new_two_seed_and_preserved_three_seed_sizes(self):
        for seeds,models,updates,windows,evaluation in (
                ([7101,7102],4,20000,320000,384),
                ([7101,7102,7103],6,30000,480000,576)):
            v=validate_model_recipe(recipe(seeds))
            self.assertEqual((v['model_count'],v['optimizer_updates'],v['sampled_windows'],
                              v['paired_evaluation_episodes']),(models,updates,windows,evaluation))

    def test_missing_pair_and_nonadjacent_pair_rejected(self):
        e=recipe([7101,7102]);e['model_order'].pop()
        with self.assertRaises(ValueError):validate_model_recipe(e)
        e=recipe([7101,7102]);e['model_order'][1],e['model_order'][2]=e['model_order'][2],e['model_order'][1]
        with self.assertRaises(ValueError):validate_model_recipe(e)

    def test_duplicate_seed_or_eval_root_rejected(self):
        for key,value in [('optimization_seeds',[7101,7101]),('evaluation_root_ids',[1]*48)]:
            e=recipe([7101,7102]);e[key]=value
            with self.assertRaises(ValueError):validate_model_recipe(e)

    def test_actual_worker_budget_expression_uses_registered_count(self):
        source=Path('research/pusht_act_pool_20261021/portable_unit/train_worker.py').read_text()
        tree=ast.parse(source)
        call=next(node for node in ast.walk(tree) if isinstance(node,ast.Call)
                  and isinstance(node.func,ast.Name) and node.func.id=='budget_check')
        e=recipe([7101,7102]);counts=validate_model_recipe(e)
        budget=dict(cu_available_observed=100,cu_per_hour_observed=1,
                    seconds_per_update_observed=1,prep_io_qualification_hours=.1,
                    max_cu=6,max_wall_seconds_per_model=6000)
        # Four fits6CU; the historical hard-coded six exceeds6CU.
        values=eval(compile(ast.fix_missing_locations(ast.Expression(ast.Tuple(elts=call.args,ctx=ast.Load()))),
                            '<actual-worker-budget-arguments>','eval'),{},
                    {'m':dict(budget=budget,experiment=e),'counts':counts})
        self.assertEqual(values[1:],(4,5000))
        self.assertLess(budget_check(*values)['estimate_cu'],6)
        with self.assertRaises(ValueError):budget_check(budget,6,5000)


if __name__=='__main__':unittest.main()
