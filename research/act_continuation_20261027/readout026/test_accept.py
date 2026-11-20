"""Synthetic numerical fixtures, never student evidence."""
import copy
import unittest
import numpy as np
from .accept import accept, audit, assets


class ReadoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        plan=audit.read(audit.OUT/'PLAN.json'); std=audit.read(audit.DATA)['stats']['action']['std']
        cls.rows=[]
        for model in audit.MODELS:
            for query in plan['queries']:
                pred=np.repeat(np.asarray(query['labels_xy_m'][0])[None],16,axis=0)
                cls.rows.append(dict(model=model, **{k:query[k] for k in ('root','quarter','t','condition')},
                    checkpoint_sha256=plan['model_bindings'][model]['checkpoint']['sha256'],
                    observation_sha256='0'*64, predicted_absolute_xy_m=pred.tolist(),
                    metrics=audit.metrics(pred,query['labels_xy_m'],std)))
        cls.terminal=dict(status='COMPLETE_FIXED_384',persisted_rows=384,child_alive=False,
                          child_exitcode=0,torn_row=False,plan_sha256=assets.PLAN_SHA)

    def test_oracle_fixture_and_missing_label_denominators(self):
        result=accept(self.rows,self.terminal)
        for row in result['summaries']:
            self.assertAlmostEqual(row['equal_root_mean_l2_mm'],row['equal_root_oracle_current_action_l2_mm'])
        tail=next(r for r in result['summaries'] if r['model']=='24_7101'
                  and r['condition']=='target_x_p030' and r['group']=='offset6_15')
        self.assertEqual((tail['total_queries'],tail['available_queries']),(48,46))

    def test_reported_metrics_cannot_hide_prediction_change(self):
        rows=copy.deepcopy(self.rows); rows[0]['predicted_absolute_xy_m'][0][0]+=1
        with self.assertRaises(ValueError): accept(rows,self.terminal)

    def test_partial_or_different_input_refused(self):
        with self.assertRaises(ValueError): accept(self.rows[:-1],self.terminal)
        rows=copy.deepcopy(self.rows); rows[96]['observation_sha256']='1'*64
        with self.assertRaises(ValueError): accept(rows,self.terminal)


if __name__=='__main__': unittest.main()
