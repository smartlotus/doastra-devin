"""Reproduce the fixed paired-difference reading from anonymous arrays."""
from pathlib import Path
import json
import numpy as np

HERE=Path(__file__).resolve().parent

def main():
    data_dir=HERE/'review_data' if (HERE/'review_data/paired_effect_data.npz').exists() else HERE
    with np.load(data_dir/'paired_effect_data.npz',allow_pickle=False) as a:
        true=a['y'].astype(np.float64)[:,1]-a['y'].astype(np.float64)[:,0]
        informative=np.abs(true)>=0.001
        out={'informative_contexts':int(informative.sum()),'informative_resets':int(len(set(a['reset'][informative].tolist()))),'arms':{}}
        for arm in ('pointwise','differential'):
            delta=a[arm+'_prediction'].astype(np.float64)[:,1]-a[arm+'_prediction'].astype(np.float64)[:,0]
            out['arms'][arm]={'pair_difference_rmse':float(np.sqrt(np.mean((delta-true)**2))),
                'correct_informative_signs':int(((np.sign(delta)==np.sign(true))&informative).sum())}
    metadata=json.loads((data_dir/'paired_effect_summary.json').read_text(encoding='utf-8'))
    for arm in ('pointwise','differential'):
        rows=[r for r in metadata['fit_records'][arm] if r['training']]
        y=np.array([r['true_difference'] for r in rows]);p=np.array([r['prediction'] for r in rows]);info=np.abs(y)>=.001
        out['arms'][arm]['training_rmse']=float(np.sqrt(np.mean((p-y)**2)))
        out['arms'][arm]['training_correct']=int(((np.sign(p)==np.sign(y))&info).sum())
        reported=metadata['fit_diagnosis'][arm]['train']
        assert abs(out['arms'][arm]['training_rmse']-reported['rmse'])<1e-12
        assert out['arms'][arm]['training_correct']==reported['correct']
    a,b=out['arms']['pointwise'],out['arms']['differential']
    admitted=out['informative_contexts']>=3 and out['informative_resets']>=2 and b['pair_difference_rmse']<a['pair_difference_rmse'] and b['correct_informative_signs']>a['correct_informative_signs']
    out['reading']='offline_paired_difference_signal' if admitted else 'offline_paired_difference_not_established'
    assert out['reading']==metadata['reading']['reading']
    print(json.dumps(out,indent=2));return out

if __name__=='__main__':main()
