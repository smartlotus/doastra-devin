"""Read only the named evidence cohorts; write an inventory beside this file.

No policy, simulator, project runtime module, or external model is loaded.
This is a planning inventory, not a replacement for experiment verification.
"""
from pathlib import Path
from collections import Counter
import hashlib
import json
from datetime import datetime, timezone
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def inspect_node(relative):
    node = ROOT / relative
    records = []
    digest = hashlib.sha256()
    for path in sorted((node / 'episodes').glob('*.json')):
        raw = path.read_bytes()
        digest.update(path.name.encode() + hashlib.sha256(raw).digest())
        records.append((path, json.loads(raw)))
    valid = [r for _, r in records if r.get('valid')]
    successes = [r for r in valid if r.get('success')]
    samples = []
    for desired in (False, True):
        candidates = [(p, r) for p, r in records if r.get('valid') and bool(r.get('success')) == desired]
        if not candidates:
            continue
        path, row = candidates[0]
        trace = (node / row['trace']).resolve()
        assert trace.is_relative_to(ROOT)
        with np.load(trace, allow_pickle=False) as z:
            shapes = {key: list(z[key].shape) for key in z.files}
            finite = all(np.isfinite(z[key]).all() for key in z.files)
        samples.append({'record': str(path.relative_to(ROOT)), 'trace': str(trace.relative_to(ROOT)),
                        'success': desired, 'sha256_matches': sha(trace) == row['trace_sha256'],
                        'shapes': shapes, 'all_finite': bool(finite), 'bytes': trace.stat().st_size})
    gate_path = node / 'gate.json'
    gate = json.loads(gate_path.read_text(encoding='utf-8'))
    return {'node': relative, 'records': len(records), 'valid': len(valid), 'successes': len(successes),
            'excluded_seeds': sorted({r['seed'] for _, r in records if not r.get('valid')}),
            'variants': dict(Counter(r.get('variant') for _, r in records)),
            'unique_resets': len({r['seed'] for _, r in records}),
            'success_steps_quantiles_0_50_90_100': np.quantile([r['steps'] for r in successes], [0,.5,.9,1]).tolist() if successes else [],
            'episode_inventory_sha256': digest.hexdigest(), 'gate_sha256': sha(gate_path),
            'gate_agrees': gate.get('observed') == len(records) and gate.get('valid') == len(valid) and gate.get('successes') == len(successes),
            'trace_samples': samples}

nodes = []
campaign = 'runs/student_campaign_20260910_095428_89133ce2'
for arm in ('current_support', 'random', 'stratified'):
    for seed in (101, 202, 303):
        nodes.append(inspect_node(f'{campaign}/eval_{arm}_{seed}'))
for updates in (1000, 4000):
    for seed in range(4301, 4305):
        nodes.append(inspect_node(f'runs/n8b_replicate_{updates}u_b10/eval_i_d24_{seed}_r{updates}'))
sources = ['src/spatial/backend.py', 'scripts/n6c_batched_eval.py', 'configs/n9_spatial_response.json',
           'reports/final_review_20260917/FINAL_REVIEW_AND_NEXT_PLAN.md',
           'reports/post_n8_closure_v2_20260921/CELL_COMPLETENESS.csv']
out = {'created_utc': datetime.now(timezone.utc).isoformat(), 'purpose': 'Planning inventory only; all record counts, two trace samples per node; no full trace verification or replay',
       'nodes': nodes, 'source_hashes': {p: sha(ROOT/p) for p in sources},
       'all_gate_counts_agree': all(n['gate_agrees'] for n in nodes),
       'total_records': sum(n['records'] for n in nodes), 'total_valid': sum(n['valid'] for n in nodes),
       'total_successes': sum(n['successes'] for n in nodes)}
(HERE/'ASSET_AUDIT.json').write_text(json.dumps(out, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
print(json.dumps({k:v for k,v in out.items() if k not in ('nodes','source_hashes')}, indent=2))
for n in nodes:
    print(n['node'], n['records'], n['valid'], n['successes'], n['success_steps_quantiles_0_50_90_100'])
