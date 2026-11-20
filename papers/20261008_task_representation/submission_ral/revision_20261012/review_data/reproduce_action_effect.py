"""Standalone numerical reproduction; Python/NumPy only, no inference."""
from pathlib import Path
import json
import numpy as np

HERE=Path(__file__).resolve().parent

def main():
    data=np.load(HERE/'development_action_effect.npz',allow_pickle=False)
    metadata=json.loads((HERE/'development_action_effect.json').read_text(encoding='utf-8'))
    y=data['validation_y'].astype(np.float64);p=data['validation_prediction'].astype(np.float64);ids=data['validation_reset']
    per_reset={}
    for sid in sorted(set(ids.tolist())):
        selected=ids==sid
        per_reset[str(sid)]={'n':int(selected.sum()),'rmse':float(np.sqrt(np.mean((p[selected]-y[selected])**2))),
                            'zero_rmse':float(np.sqrt(np.mean(y[selected]**2))),
                            'mae':float(np.mean(np.abs(p[selected]-y[selected]))),
                            'zero_mae':float(np.mean(np.abs(y[selected])))}
    macro=float(np.mean([r['rmse'] for r in per_reset.values()]));zero=float(np.mean([r['zero_rmse'] for r in per_reset.values()]))
    hp=data['heldout_prediction'];margin=float(hp[1]-hp[0])
    lookup=dict(zip(data['validation_indices'].tolist(),p.tolist()))
    comparisons=[]
    for r in metadata['unique_input_action_comparisons']:
        if r['split']!='validation':continue
        a,b=r['compiled_indices'];truth=float(r['progress_changes'][1]-r['progress_changes'][0]);predicted=lookup[b]-lookup[a]
        comparisons.append({'reset':r['reset'],'step':r['step'],'observed_right_minus_left':truth,
                            'predicted_right_minus_left':predicted,
                            'direction':'tie_in_observed_labels' if truth==0 else 'correct' if truth*predicted>0 else 'incorrect_or_predicted_tie'})
    result={'per_reset':per_reset,'macro_rmse':macro,'zero_macro_rmse':zero,
            'macro_mae':float(np.mean([r['mae'] for r in per_reset.values()])),
            'zero_macro_mae':float(np.mean([r['zero_mae'] for r in per_reset.values()])),
            'heldout_corrected_minus_base':margin,
            'reading':'offline_action_effect_signal' if macro<zero and margin>=.001 else 'offline_action_effect_not_established',
            'validation_action_comparisons':comparisons,'scope':'Saved predictions and supplied paired-record arithmetic;no training rerun or independent confirmation'}
    (HERE/'reproduced_action_effect.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))
    return result

if __name__=='__main__':main()
