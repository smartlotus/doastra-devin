"""Standalone selected-development counts and stored physical-suffix comparison."""
from pathlib import Path
import json
import numpy as np


def main():
    folder=Path(__file__).resolve().parent
    source=json.loads((folder/'development_temporal.json').read_text())
    groups={}
    for r in source['outcomes']:
        g=groups.setdefault(r['model'],{})
        if r['reset_seed'] in g:raise ValueError('duplicate developmental outcome')
        g[r['reset_seed']]=int(r['success'])
    expected={f'{a}_{s}' for s in (6101,6102) for a in ('stateless','sequence')}
    if set(groups)!=expected or any(len(g)!=5 for g in groups.values()):raise ValueError('temporal membership')
    pairs={}
    for seed in (6101,6102):
        control=groups[f'stateless_{seed}'];candidate=groups[f'sequence_{seed}']
        if set(control)!=set(candidate):raise ValueError('temporal pairing')
        pairs[str(seed)]={'sequence_only_successes':sum(candidate[k] and not control[k] for k in control),
                          'stateless_only_successes':sum(control[k] and not candidate[k] for k in control)}
    with np.load(folder/'development_temporal_traces.npz',allow_pickle=False) as f:
        stationary=next(i for i in range(len(f['sequence_block'])) if np.array_equal(f['sequence_block'][i:],np.broadcast_to(f['sequence_block'][i],f['sequence_block'][i:].shape)))
        trace={'sequence_and_old_hard_entire_block_xy_identical':bool(np.array_equal(f['sequence_block'],f['old_hard_block'])),
               'sequence_and_old_hard_entire_yaw_identical':bool(np.array_equal(f['sequence_yaw'],f['old_hard_yaw'])),
               'block_stationary_suffix_step':stationary,
               'sequence_active_steps':f['sequence_replan_steps'][f['sequence_weight']>0].tolist(),
               'old_hard_active_calls':int((f['old_hard_weight']>0).sum()),
               'sequence_and_old_hard_actions_max_mm':float(np.max(np.abs(f['sequence_action']-f['old_hard_action']))*1000),
               'sequence_and_old_hard_ee_max_mm':float(np.max(np.abs(f['sequence_ee']-f['old_hard_ee']))*1000)}
    result={'summary':{k:{'successes':sum(g.values()),'n':5} for k,g in groups.items()},'pairs':pairs,'loss_case':trace,
            'scope':'20 selected developmental outcomes;descriptive counts and supplied physical arrays;not independent confirmation or a full pixel/model rerun'}
    (folder/'reproduced_temporal.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print('Temporal source data reproduced:20 separate developmental outcomes and full supplied block/yaw suffix.')
    return result


if __name__=='__main__':main()
