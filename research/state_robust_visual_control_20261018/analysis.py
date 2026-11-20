"""Prospective root-paired P2 development screen; never calls a policy or simulator."""
import itertools
import numpy as np


def evaluate(rows, contract):
    roots = contract['roots']
    seeds = contract['seeds']
    cells = contract['conditions']
    if len(set(roots)) != len(roots) or len(set(seeds)) != len(seeds):
        raise ValueError('Duplicate registered root or optimizer seed')
    if len(roots) < 2 or len(seeds) < 2 or cells != [
            'home', 'target_x_m030', 'target_x_p030', 'target_y_m030', 'target_y_p030']:
        raise ValueError('Exact prospective seed/window design required')
    expected = set(itertools.product(roots, seeds, cells, ('FULL', 'MASK')))
    found = {}
    for row in rows:
        key = (row['root'], row['seed'], row['condition'], row['arm'])
        if key not in expected or key in found:
            raise ValueError('Unexpected or duplicate evaluation unit')
        for name in ('success', 'valid', 'initial_success'):
            if type(row[name]) is not bool:
                raise ValueError('Saved predicates must be literal booleans')
        if row['initial_success'] and (row['valid'] or row['success']):
            raise ValueError('Initial success cannot become controlled policy success')
        found[key] = row
    invalid = [key for key, row in found.items() if not row['valid']]
    if set(found) != expected or invalid:
        return dict(status='INCOMPLETE', registered=len(expected), observed=len(found),
                    missing=len(expected - set(found)), invalid_units=len(invalid),
                    promotion=False, no_replacement=True,
                    scope='No smaller-denominator substitute for the registered comparison')
    # Keep every condition and optimizer seed attached to the same sampled root.
    differences = np.empty((len(roots), len(seeds), len(cells)), dtype=np.float64)
    counts = {}
    paired_rows = []
    for i, root in enumerate(roots):
        for j, seed in enumerate(seeds):
            for k, cell in enumerate(cells):
                full = int(found[root, seed, cell, 'FULL']['success'])
                mask = int(found[root, seed, cell, 'MASK']['success'])
                differences[i,j,k] = mask - full
                paired_rows.append(dict(root=root, seed=seed, condition=cell,
                                        full=full, mask=mask, difference=mask-full))
    for seed in seeds:
        counts[str(seed)] = {
            cell: {arm:sum(int(found[root,seed,cell,arm]['success']) for root in roots)
                   for arm in ('FULL', 'MASK')} for cell in cells}
    root_id = differences[:,:,0].mean(axis=1)
    root_ood = differences[:,:,1:].mean(axis=(1,2))
    rng = np.random.default_rng(contract['statistics']['bootstrap_seed'])
    indices = rng.integers(len(roots), size=(contract['statistics']['bootstrap_repeats'],len(roots)))
    id_interval = np.quantile(root_id[indices].mean(1), [.025,.975])
    ood_interval = np.quantile(root_ood[indices].mean(1), [.025,.975])
    per_seed_id = differences[:,:,0].mean(axis=0)
    per_seed_ood = differences[:,:,1:].mean(axis=(0,2))
    windows = dict(x=float(differences[:,:,1:3].mean()), y=float(differences[:,:,3:5].mean()))
    leave_one_out = (root_ood.sum()-root_ood)/(len(roots)-1)
    gates = dict(
        id_difference_at_least_minus5pp=bool(root_id.mean() >= -.05 - 1e-12),
        each_seed_id_difference_at_least_minus5pp=bool(np.all(per_seed_id >= -.05 - 1e-12)),
        ood_difference_at_least10pp=bool(root_ood.mean() >= .10 - 1e-12),
        ood_root_cluster_interval_lower_positive=bool(ood_interval[0] > 0),
        each_seed_ood_positive=bool(np.all(per_seed_ood > 0)),
        both_xy_windows_positive=bool(all(v > 0 for v in windows.values())),
        leave_each_root_out_ood_positive=bool(np.all(leave_one_out > 0)),
    )
    return dict(status='PASS' if all(gates.values()) else 'FAIL', promotion=all(gates.values()),
        registered=len(expected), observed=len(found), valid=len(found), gates=gates,
        counts=counts, paired_rows=paired_rows, id_difference_pp=float(root_id.mean()*100),
        ood_difference_pp=float(root_ood.mean()*100),
        pointwise_root_cluster_95_intervals_pp=dict(id=(id_interval*100).tolist(),ood=(ood_interval*100).tolist()),
        per_seed_id_difference_pp=(per_seed_id*100).tolist(),
        per_seed_ood_difference_pp=(per_seed_ood*100).tolist(),
        window_difference_pp={k:v*100 for k,v in windows.items()},
        smallest_leave_one_root_out_ood_difference_pp=float(leave_one_out.min()*100),
        scope='Opened-root development screen, one training realization per seed/arm; not independent confirmation, equivalence or causal shortcut identification',
        method_effectiveness_independently_established=False)
