"""Read-only outcome analysis of the exact interrupted first development operation."""
import json
from manipulation_lab.storage import ROOT, PROJECT, read_json, file_hash
from manipulation_lab.cubeplace_unit import verify_final_models
from manipulation_lab.cubeplace_statistics import summarize


models = verify_final_models()
rows, runs = [], []
for seed in (886101, 886102):
    for arm in ('A', 'B'):
        run = ROOT / f'runs/evaluation/cubeplace_memory_20261009_CP3_{arm}_{seed}'
        receipts = []
        if run.exists():
            manifest = read_json(run / 'manifest.json')
            for job in manifest['jobs']:
                path = run / 'episodes' / f"{job['index']:03d}"
                if not path.exists():
                    if (run / 'episodes' / f".pending-{job['index']:03d}").exists():
                        rows.append({'initial_id': job['seed'], 'optimizer_seed': seed, 'arm': arm,
                                     'status': 'technical_missing'})
                    continue
                receipt = read_json(path / 'episode.json')
                if receipt['identity'] != manifest['identity_hash'] or file_hash(path / 'trace.npz') != receipt['trace_sha256']:
                    raise ValueError('Committed evaluation receipt/trace identity mismatch')
                receipts.append(receipt)
                rows.append({'initial_id': receipt['seed'], 'optimizer_seed': seed, 'arm': arm,
                             'status': 'eligible', 'success': bool(receipt['success'])})
        runs.append({'arm': arm, 'seed': seed, 'committed': len(receipts),
                     'successes': sum(r['success'] for r in receipts), 'lifted': sum(r['lifted'] for r in receipts),
                     'missing_unstarted_or_interrupted': 20-len(receipts),
                     'pending_units': [p.name for p in (run/'episodes').glob('.pending*')] if run.exists() else []})
result = {'status': 'TECHNICALLY_INCOMPLETE_DISK_FULL', 'models': models, 'runs': runs,
          'paired_summary': summarize(rows, range(910000,910020)),
          'scope': 'all committed receipt identities and trace hashes verified; receipt outcomes not independently recomputed here',
          'CP4': 'NOT_ADMITTED_INCOMPLETE_CP3', 'scientific_claim': 'no estimable two-seed intervention effect'}
output = PROJECT / 'reports/cubeplace_support_20261009/INTERRUPTED_RESULT_ANALYSIS.json'
output.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
print(json.dumps(result, indent=2))
